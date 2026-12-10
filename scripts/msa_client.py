"""Minimal HTTP client for the protein MSA workflow used by Protenix.

Protocol reference: Protenix's protein MSA client (Apache-2.0).
https://github.com/bytedance/Protenix/tree/main/protenix/web_service
"""

import argparse
import base64
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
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


def request(url: str, authorization: str | None, timeout: float, form: dict | None = None):
    payload = urlencode(form).encode("utf-8") if form is not None else None
    req = Request(url, data=payload, headers={"User-Agent": "structure_ppi"})
    if authorization is not None:
        req.add_unredirected_header("Authorization", authorization)
    try:
        return urlopen(req, timeout=timeout)
    except HTTPError as exc:
        code = exc.code
        exc.close()
        if code in (401, 403):
            raise RuntimeError(f"MSA server denied access (HTTP {code}); configure authorized credentials via "
                               f"{config.MSA_USERNAME_ENV} and {config.MSA_PASSWORD_ENV}") from None
        raise RuntimeError(f"MSA server returned HTTP {code}") from None


def read_ticket(response) -> dict:
    with response:
        try:
            ticket = json.load(response)
        except ValueError as exc:
            raise RuntimeError("MSA server returned an invalid ticket response") from exc
    if not isinstance(ticket, dict) or not isinstance(ticket.get("status"), str):
        raise RuntimeError("MSA server response is missing a ticket status")
    return ticket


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
        time.sleep(min(config.MSA_POLL_SECONDS, remaining_time()))
        status = read_ticket(request(f"{base_url}/ticket/{ticket_id}", authorization, request_timeout()))["status"]
    if status != "COMPLETE":
        raise RuntimeError(f"MSA server returned status {status}")

    with request(f"{base_url}/result/download/{ticket_id}", authorization, request_timeout()) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.removeprefix("./") == config.MSA_SERVER_A3M_FILENAME:
                    with archive.extractfile(member) as source, output.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    return
    raise RuntimeError(f"MSA archive is missing {config.MSA_SERVER_A3M_FILENAME}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("timeout", type=float)
    args = parser.parse_args()
    try:
        _, sequence = args.fasta.read_text(encoding="utf-8").split("\n", 1)
        fetch_alignment(sequence.strip(), args.output, args.timeout)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, EOFError) as exc:
        parser.exit(1, f"msa: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
