"""Download PhysioNet databases and check each file against PhysioNet's checksums."""

import hashlib
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://physionet-open.s3.amazonaws.com/{db}/1.0.0/"
EXTENSIONS = ("hea", "dat", "atr")
# Record names become file names, so anything like "../x" is refused.
RECORD_NAME = re.compile(r"[A-Za-z0-9_]+")
ATTEMPTS = 3
TIMEOUT_S = 60


def parse_records(text: str) -> list[str]:
    """Read the RECORDS file: one record name per line."""
    names = text.split()
    bad = [name for name in names if not RECORD_NAME.fullmatch(name)]
    if bad:
        raise ValueError(f"unexpected record names: {bad[:3]}")
    return names


def parse_checksums(text: str) -> dict[str, str]:
    """Read SHA256SUMS.txt: a hash and a file name on each line."""
    pairs = (line.split(maxsplit=1) for line in text.splitlines() if line.strip())
    return {name.strip(): digest for digest, name in pairs}


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url: str) -> bytes:
    """Get a URL, trying a few times because long downloads sometimes drop."""
    request = urllib.request.Request(url, headers={"User-Agent": "heartbeat-classifier"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                data: bytes = response.read()
                return data
        except OSError:
            if attempt == ATTEMPTS:
                raise
    raise AssertionError("unreachable")


def download_file(url: str, target: Path, digest: str) -> None:
    """Fetch one file, unless a correct copy is already there."""
    if target.exists() and sha256_of(target) == digest:
        return
    part = target.with_name(target.name + ".part")
    part.write_bytes(fetch(url))
    if sha256_of(part) != digest:
        part.unlink()
        raise ValueError(f"checksum mismatch: {url}")
    part.replace(target)


def download_database(db: str, raw_dir: Path, workers: int = 8) -> list[str]:
    """Download header, signal and annotation files for every record. Returns the records."""
    base = BASE_URL.format(db=db)
    folder = raw_dir / db
    folder.mkdir(parents=True, exist_ok=True)
    records_text = fetch(base + "RECORDS")
    records = parse_records(records_text.decode())
    checksums = parse_checksums(fetch(base + "SHA256SUMS.txt").decode())
    (folder / "RECORDS").write_bytes(records_text)

    names = [f"{record}.{ext}" for record in records for ext in EXTENSIONS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(download_file, base + n, folder / n, checksums[n]) for n in names]
        for job in jobs:
            job.result()
    return records
