"""Fetch one protein alignment from a ColabFold-compatible ticket server."""

import argparse
import base64
import json
import os
import re
import shutil
import tarfile
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

if __package__:
    from . import config
else:
    import config


def server_settings(url: str | None = None) -> tuple[str, str | None]:
    url = (url or os.environ.get(config.MSA_SERVER_ENV) or config.MSA_SERVER_URL).rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise ValueError("MSA server must be an HTTP(S) base URL without credentials, a query or a fragment")
    if parsed.hostname in (urlsplit(config.COLABFOLD_MSA_URL).hostname, urlsplit(config.DEEPFOLD_MSA_URL).hostname):
        if parsed.scheme != "https":
            raise ValueError("Public MSA servers require HTTPS")
        return url, None
    username = os.environ.get(config.MSA_USERNAME_ENV)
    password = os.environ.get(config.MSA_PASSWORD_ENV)
    if bool(username) != bool(password):
        raise ValueError(f"Set both {config.MSA_USERNAME_ENV} and {config.MSA_PASSWORD_ENV} for MSA server authentication")
    if not username:
        return url, None
    if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Authenticated MSA server access requires HTTPS")
    credentials = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return url, f"Basic {credentials}"


def server_urls(override: str | None = None) -> tuple[str, ...]:
    override = override or os.environ.get(config.MSA_SERVER_ENV)
    urls = (override,) if override else (config.MSA_SERVER_URL, config.MSA_FALLBACK_URL)
    return tuple(dict.fromkeys(server_settings(url)[0] for url in urls if url))


def request(url: str, authorization: str | None, timeout: float, form: dict | None = None):
    payload = urlencode(form).encode("utf-8") if form is not None else None
    req = Request(url, data=payload, headers={"User-Agent": "structppi/0.1 (https://github.com/huangyao110/structure_ppi)"})
    if authorization is not None:
        req.add_unredirected_header("Authorization", authorization)
    try:
        return urlopen(req, timeout=timeout)
    except HTTPError as exc:
        code = exc.code
        with exc:
            try:
                body = json.loads(exc.read(4096))
            except ValueError:
                body = None
        detail = (body.get("msg") or body.get("message")) if isinstance(body, dict) else None
        reason = f"MSA server returned HTTP {code}"
        if isinstance(detail, str) and detail.strip():
            reason += ": " + " ".join(detail.split())[:512]
        elif code == 401:
            reason += f": configure authorized credentials via {config.MSA_USERNAME_ENV} and {config.MSA_PASSWORD_ENV}"
        raise RuntimeError(reason) from None


def read_ticket(response) -> dict:
    with response:
        try:
            ticket = json.load(response)
        except ValueError as exc:
            raise RuntimeError("MSA server returned an invalid ticket response") from exc
    if not isinstance(ticket, dict) or not isinstance(ticket.get("status"), str):
        raise RuntimeError("MSA server response is missing a ticket status")
    return ticket


def unpack_alignment(response, output: Path, sequence: str) -> None:
    from Bio.SeqIO.FastaIO import SimpleFastaParser

    # Stage named regular files only. Archive order and compression differ by provider.
    filenames = (config.MSA_SERVER_A3M_FILENAME, *config.MSA_DATABASE_FILES)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        with tarfile.open(fileobj=response, mode="r|*") as archive:
            for member in archive:
                name = member.name.removeprefix("./")
                if member.isfile() and name in filenames:
                    with archive.extractfile(member) as source, (root / name).open("xb") as dest:
                        shutil.copyfileobj(source, dest)

        legacy = root / config.MSA_SERVER_A3M_FILENAME
        databases = [root / name for name in config.MSA_DATABASE_FILES]
        sources = [legacy] if legacy.is_file() else databases
        if not sources[0].is_file():
            raise ValueError(f"MSA archive is missing {legacy.name} or {databases[0].name}")
        merged = root / "merged.a3m"
        seen = set()
        with merged.open("w", encoding="utf-8") as dest:
            for source in sources:
                if not source.is_file() or (source != sources[0] and source.stat().st_size == 0):
                    continue
                with source.open(encoding="utf-8") as handle:
                    records = SimpleFastaParser(handle)
                    header, query = next(records, ("", ""))
                    if not header or query.rstrip("\x00").upper() != sequence.upper():
                        raise ValueError(f"{source.name}: first sequence does not match the input")
                    if source == sources[0]:
                        dest.write(f">{header}\n{sequence.upper()}\n")
                    for title, row in records:
                        row = row.rstrip("\x00")
                        columns = re.sub(r"[a-z.]", "", row)
                        if not title or len(columns) != len(sequence) or not re.fullmatch(r"[A-Z-]+", columns):
                            raise ValueError(f"{source.name}: invalid A3M alignment row")
                        # DeepFold can return the same records in both database files.
                        record = (title, row)
                        if record not in seen:
                            seen.add(record)
                            dest.write(f">{title}\n{row}\n")
        merged.replace(output)


def fetch_alignment(sequence: str, output: Path, timeout: float, url: str | None = None) -> None:
    base_url, authorization = server_settings(url)
    deadline = time.monotonic() + timeout

    def remaining_time() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MSA job timed out")
        return remaining

    def request_timeout() -> float:
        return min(remaining_time(), config.MSA_REQUEST_TIMEOUT)

    ticket = read_ticket(request(f"{base_url}/ticket/msa", authorization, request_timeout(),
                                 {"q": f">101\n{sequence}\n", "mode": "env", "email": ""}))
    ticket_id = ticket.get("id")
    status = ticket["status"]
    if status in ("ERROR", "MAINTENANCE", "RATELIMIT"):
        raise RuntimeError(f"MSA server returned status {status}")
    if not isinstance(ticket_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ticket_id):
        raise RuntimeError("MSA server response is missing a valid ticket ID")

    while status in ("PENDING", "RUNNING", "UNKNOWN"):
        time.sleep(min(config.MSA_POLL_SECONDS, timeout / 4, remaining_time()))
        status = read_ticket(request(f"{base_url}/ticket/{ticket_id}", authorization, request_timeout()))["status"]
    if status != "COMPLETE":
        raise RuntimeError(f"MSA server returned status {status}")

    with request(f"{base_url}/result/download/{ticket_id}", authorization, request_timeout()) as response:
        unpack_alignment(response, output, sequence)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("timeout", type=float)
    args = parser.parse_args()
    try:
        _, sequence = args.fasta.read_text(encoding="utf-8").split("\n", 1)
        fetch_alignment(sequence.strip(), args.output, args.timeout)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, HTTPException, EOFError) as exc:
        parser.exit(1, f"msa: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
