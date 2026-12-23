import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_dataset.py"
SPEC = importlib.util.spec_from_file_location("download_dataset", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
download_dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download_dataset)


CSV_BYTES = b"Date,Time,S1_Temp\n2017/12/22,10:00:00,25.0\n"
ALTERNATE_CSV_BYTES = b"Date,Time,S1_Temp\n2017/12/22,10:01:00,25.1\n"


class FakeResponse:
    def __init__(self, data: bytes):
        self._data = data
        self.headers = {"Content-Type": "text/csv"}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self._data


def _stub_download(monkeypatch, data: bytes, expected: bytes = CSV_BYTES):
    observed_hash = hashlib.sha256(data).hexdigest()
    expected_hash = hashlib.sha256(expected).hexdigest()
    monkeypatch.setattr(download_dataset, "EXPECTED_DATASET_SHA256", expected_hash, raising=False)
    monkeypatch.setattr(download_dataset, "urlopen", lambda request, timeout: FakeResponse(data))
    return expected_hash, observed_hash


def test_expected_checksum_is_the_analysed_release_dataset():
    assert download_dataset.EXPECTED_DATASET_SHA256 == (
        "c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c"
    )


def test_matching_digest_writes_csv_and_checksum_sidecar(tmp_path, monkeypatch):
    expected_hash, observed_hash = _stub_download(monkeypatch, CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"

    result = download_dataset.download(destination)

    assert result == expected_hash == observed_hash
    assert destination.read_bytes() == CSV_BYTES
    assert destination.with_suffix(".csv.sha256").read_text(encoding="utf-8") == (
        f"{observed_hash}  {destination.name}\n"
    )


def test_mismatched_digest_is_rejected_before_creating_files(tmp_path, monkeypatch):
    expected_hash, observed_hash = _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"
    sidecar = destination.with_suffix(".csv.sha256")

    with pytest.raises(ValueError) as exc_info:
        download_dataset.download(destination)

    message = str(exc_info.value)
    assert expected_hash in message
    assert observed_hash in message
    assert "--allow-dataset-version-change" in message
    assert not destination.exists()
    assert not sidecar.exists()


def test_force_does_not_bypass_checksum_and_preserves_existing_files(tmp_path, monkeypatch):
    expected_hash, observed_hash = _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"
    sidecar = destination.with_suffix(".csv.sha256")
    destination.write_bytes(b"previous dataset bytes")
    sidecar.write_text("previous checksum\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        download_dataset.download(destination, force=True)

    assert expected_hash in str(exc_info.value)
    assert observed_hash in str(exc_info.value)
    assert destination.read_bytes() == b"previous dataset bytes"
    assert sidecar.read_text(encoding="utf-8") == "previous checksum\n"


def test_explicit_opt_in_accepts_alternate_version_and_records_observed_hash(tmp_path, monkeypatch):
    expected_hash, observed_hash = _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"

    result = download_dataset.download(destination, allow_dataset_version_change=True)

    assert result == observed_hash
    assert result != expected_hash
    assert destination.read_bytes() == ALTERNATE_CSV_BYTES
    assert destination.with_suffix(".csv.sha256").read_text(encoding="utf-8") == (
        f"{observed_hash}  {destination.name}\n"
    )


def test_version_opt_in_does_not_imply_permission_to_overwrite(tmp_path, monkeypatch):
    _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"
    destination.write_bytes(b"existing dataset")

    with pytest.raises(FileExistsError, match="--force"):
        download_dataset.download(destination, allow_dataset_version_change=True)

    assert destination.read_bytes() == b"existing dataset"


def test_force_and_version_opt_in_are_independent_permissions(tmp_path, monkeypatch):
    _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"
    sidecar = destination.with_suffix(".csv.sha256")
    destination.write_bytes(b"old dataset")
    sidecar.write_text("old checksum\n", encoding="utf-8")

    digest = download_dataset.download(
        destination,
        force=True,
        allow_dataset_version_change=True,
    )

    assert digest == hashlib.sha256(ALTERNATE_CSV_BYTES).hexdigest()
    assert destination.read_bytes() == ALTERNATE_CSV_BYTES
    assert sidecar.read_text(encoding="utf-8") == f"{digest}  {destination.name}\n"


def test_cli_warns_when_an_alternate_dataset_version_is_accepted(tmp_path, monkeypatch, capsys):
    _stub_download(monkeypatch, ALTERNATE_CSV_BYTES)
    destination = tmp_path / "Occupancy_Estimation.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["download_dataset.py", "--output", str(destination), "--allow-dataset-version-change"],
    )

    download_dataset.main()

    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "expected dataset checksum" in output
    assert hashlib.sha256(ALTERNATE_CSV_BYTES).hexdigest() in output
