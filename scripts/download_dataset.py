""""Download the official UCI Room Occupancy Estimation CSV."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

DATA_URL = "https://archive.ics.uci.edu/static/public/864/data.csv"
EXPECTED_DATASET_SHA256 = "c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c"
DEFAULT_DESTINATION = Path(__file__).resolve().parents[1] / "data" / "raw" / "Occupancy_Estimation.csv"


def download(
    destination: Path,
    force: bool = False,
    allow_dataset_version_change: bool = False,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(f"{destination} already exists; use --force to replace it")

    request = Request(DATA_URL, headers={"User-Agent": "sensor-trustworthiness-research/0.1"})
    with urlopen(request, timeout=60) as response:
        content_type = response.headers.get("Content-Type", "")
        data = response.read()
    if not data.startswith(b"Date,Time,"):
        raise ValueError(f"Unexpected content returned by UCI (Content-Type: {content_type})")

    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_DATASET_SHA256 and not allow_dataset_version_change:
        raise ValueError(
            "UCI dataset checksum mismatch: "
            f"expected {EXPECTED_DATASET_SHA256}, observed {digest}. "
            "Review the upstream dataset change before accepting it with "
            "--allow-dataset-version-change. No files were written."
        )

    destination.write_bytes(data)
    destination.with_suffix(destination.suffix + ".sha256").write_text(
        f"{digest}  {destination.name}\n", encoding="utf-8"
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-dataset-version-change",
        action="store_true",
        help="accept a UCI dataset whose SHA-256 differs from the analysed version",
    )
    args = parser.parse_args()
    digest = download(
        args.output,
        force=args.force,
        allow_dataset_version_change=args.allow_dataset_version_change,
    )
    if digest != EXPECTED_DATASET_SHA256:
        print(
            "WARNING: accepted a dataset checksum that differs from the expected dataset checksum "
            f"({EXPECTED_DATASET_SHA256}); observed {digest}. Review the resulting analysis before use."
        )
    print(f"Downloaded: {args.output}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
