"""Check that this machine can build the project. Prints OK or MISSING, with a fix.

Standard library only, so it runs before any dependency is installed.
"""

import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

MIN_FREE_GB = 5
TIMEOUT_S = 20

URLS = {
    "PyPI": "https://pypi.org/simple/torch/",
    "npm": "https://registry.npmjs.org/vite",
    "PhysioNet data": "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/RECORDS",
}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    fix: str


def command_works(args: Sequence[str]) -> bool:
    """True if the program exists and exits with code 0."""
    try:
        result = subprocess.run(args, capture_output=True, timeout=TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def url_reachable(url: str) -> bool:
    """True if the server answers. Reads one byte, not the whole page."""
    request = urllib.request.Request(url, headers={"User-Agent": "preflight"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            response.read(1)
    except OSError:
        return False
    return True


def run_checks() -> list[Check]:
    tools = [
        ("git", ["git", "--version"], "install git with your package manager"),
        ("make", ["make", "--version"], "install make with your package manager"),
        ("node", ["node", "--version"], "install Node.js, for example with nvm"),
        ("npm", ["npm", "--version"], "install Node.js, which includes npm"),
        ("uv", ["uv", "--version"], "see https://docs.astral.sh/uv/"),
        ("Python 3.12", ["uv", "python", "find", "3.12"], "uv python install 3.12"),
        ("NVIDIA GPU", ["nvidia-smi"], "install or repair the NVIDIA driver"),
    ]
    checks = [Check(name, command_works(args), fix) for name, args, fix in tools]

    free_gb = shutil.disk_usage(".").free / 1e9
    checks.append(
        Check(
            f"disk ({free_gb:.0f} GB free)",
            free_gb >= MIN_FREE_GB,
            f"free at least {MIN_FREE_GB} GB",
        )
    )

    for name, url in URLS.items():
        checks.append(Check(name, url_reachable(url), f"check the network can reach {url}"))
    return checks


def format_check(check: Check) -> str:
    if check.ok:
        return f"OK       {check.name}"
    return f"MISSING  {check.name}  ->  fix: {check.fix}"


def report(checks: Sequence[Check]) -> int:
    """Print every check. Return 1 if any is missing, else 0."""
    for check in checks:
        print(format_check(check))
    return 0 if all(check.ok for check in checks) else 1


if __name__ == "__main__":
    sys.exit(report(run_checks()))
