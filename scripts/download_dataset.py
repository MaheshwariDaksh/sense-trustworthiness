"""Download the official UCI Room Occupancy Estimation CSV."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

DATA_URL = "https://archive.ics.uci.edu/static/public/864/data.csv"
DEFAULT_DESTINATION = Path(__file__).resolve().parents[1] / "data" / "raw" / "Occupancy_Estimation.csv"


def download(destination: Path, force: bool = False) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(f"{destination} already exists; use --force to replace it")

    request = Request(DATA_URL, headers={"User-Agent": "sensor-trustworthiness-research/0.1"})
    with urlopen(request, timeout=60) as response:
        content_type = response.headers.get("Content-Type", "")
        data = response.read()
    if not data.startswith(b"Date,Time,"):
        raise ValueError(f"Unexpected content returned by UCI (Content-Type: {content_type})")

    destination.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    destination.with_suffix(destination.suffix + ".sha256").write_text(
        f"{digest}  {destination.name}\n", encoding="utf-8"
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    digest = download(args.output, force=args.force)
    print(f"Downloaded: {args.output}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
