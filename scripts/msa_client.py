"""Fetch one alignment from a local MSA DB Server or a ColabFold ticket server."""

import argparse
import base64
import json
import os
import re
import shutil
import socket
import tarfile
import time
import tomllib
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

if __package__:
    from . import config
else:
    import config


@dataclass(frozen=True)
class LocalServer:
    url: str
    interface: str | None

    def connect(self, timeout: float) -> HTTPConnection:
        parsed = urlsplit(self.url)
        conn = HTTPConnection(parsed.hostname, parsed.port, timeout=min(timeout, config.MSA_REQUEST_TIMEOUT))
        if self.interface is None:
            conn.connect()
        else:
            # A TUN route can intercept even requests that ignore HTTP_PROXY.
            if not hasattr(socket, "SO_BINDTODEVICE"):
                raise ValueError("MSA interface binding requires Linux")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(conn.timeout)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, self.interface.encode() + b"\0")
                sock.connect((conn.host, conn.port))
            except OSError as exc:
                sock.close()
                raise OSError(f"Cannot reach {self.url} via {self.interface}: {exc}") from exc
            conn.sock = sock
        # The synchronous request can take longer than the connection timeout.
        conn.sock.settimeout(timeout)
        return conn


def local_server(override: str | None = None) -> LocalServer | None:
    root = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    path = root / "structppi" / "msa.toml"
    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    url = settings.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{path}: missing local MSA server url")
    url = url.rstrip("/")
    selected = override or os.environ.get(config.MSA_SERVER_ENV)
    if selected and selected != "local" and selected.rstrip("/") != url:
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or not parsed.hostname or parsed.username is not None or parsed.query
            or parsed.fragment or not IPv4Address(parsed.hostname).is_private or parsed.port == 0):
        raise ValueError(f"{path}: expected an HTTP base URL with a private IPv4 address")
    interface = settings.get("interface")
    if interface is not None and (not isinstance(interface, str) or not re.fullmatch(r"[\w.:-]+", interface)):
        raise ValueError(f"{path}: invalid network interface")
    return LocalServer(url, interface)


def is_colabfold(url: str) -> bool:
    host = urlsplit(url).hostname
    return host is not None and host.rstrip(".") == urlsplit(config.COLABFOLD_MSA_URL).hostname


def server_settings(url: str | None = None) -> tuple[str, str | None]:
    url = (url or os.environ.get(config.MSA_SERVER_ENV) or config.MSA_SERVER_URL).rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise ValueError("MSA server must be an HTTP(S) base URL without credentials, a query or a fragment")
    if is_colabfold(url) or parsed.hostname.rstrip(".") == urlsplit(config.DEEPFOLD_MSA_URL).hostname:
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
    """Resolve one selection to its primary URL and any sequential fallback."""
    if override is not None and not override.strip():
        raise ValueError("--msa-server requires a service name or URL")
    if override == "colabfold":
        return (config.COLABFOLD_MSA_URL,)
    if local := local_server(override):
        return (local.url,)
    if override == "local":
        raise ValueError("--msa-server local requires a local MSA server url in structppi/msa.toml")
    override = override or os.environ.get(config.MSA_SERVER_ENV)
    urls = (override,) if override else (config.MSA_SERVER_URL, config.MSA_FALLBACK_URL)
    return tuple(dict.fromkeys(server_settings(url)[0] for url in urls if url))


ServerSelection = str | Sequence[str] | None


@dataclass(frozen=True)
class ServerPlan:
    primary: str
    fallback: str | None = None
    parallel: str | None = None


def server_plan(selection: ServerSelection) -> ServerPlan:
    """Parallel dispatch is opt-in. The default public pair is a failover chain."""
    if selection is None or isinstance(selection, str):
        return ServerPlan(*server_urls(selection))
    urls = tuple(dict.fromkeys(server_urls(name)[0] for name in selection))
    if len(urls) == 1:
        return ServerPlan(urls[0])
    public = [url for url in urls if is_colabfold(url)]
    if len(urls) != 2 or len(public) != 1:
        raise ValueError("--msa-server accepts one service, or local (or one URL) together with colabfold")
    primary, = (url for url in urls if url != public[0])
    return ServerPlan(primary, parallel=public[0])


def request(url: str, authorization: str | None, timeout: float, form: dict | None = None):
    payload = urlencode(form).encode("utf-8") if form is not None else None
    req = Request(url, data=payload, headers={"User-Agent": f"structppi/{config.__version__} ({config.PROJECT_URL})"})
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


def write_alignment(sources: list[Path], output: Path, sequence: str) -> None:
    from Bio.SeqIO.FastaIO import SimpleFastaParser

    merged = sources[0].parent / "merged.a3m"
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


def unpack_alignment(response, output: Path, sequence: str) -> None:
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
        write_alignment(sources, output, sequence)


def fetch_local_alignment(server: LocalServer, sequence: str, output: Path, timeout: float) -> None:
    # Use a direct connection without proxy discovery, redirects or public failover.
    path = urlsplit(server.url).path + "/msa/a3m"
    payload = json.dumps({"sequence": sequence, "name": "101"}).encode("utf-8")
    with closing(server.connect(timeout)) as conn:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json", "Accept": "text/plain"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Local MSA server returned HTTP {response.status} {response.reason}")
            with TemporaryDirectory(dir=output.parent) as temporary:
                source = Path(temporary) / config.MSA_SERVER_A3M_FILENAME
                with source.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
                if response.length:
                    raise RuntimeError("Incomplete A3M response from local MSA server")
                write_alignment([source], output, sequence)


def fetch_alignment(sequence: str, output: Path, timeout: float, url: str | None = None) -> None:
    if local := local_server(url):
        fetch_local_alignment(local, sequence, output, timeout)
        return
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
