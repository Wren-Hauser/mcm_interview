import gzip
import json
from pathlib import Path

import pytest

from algoseek_pipeline import ingest
from algoseek_pipeline.config import Settings
from algoseek_pipeline.storage import LocalStore, S3Store
from tests.helpers import SAMPLE, corrupt

KEY = "date=20260102/secid=9899112/run={run}/sample_data.csv"


@pytest.fixture
def sample_bytes() -> bytes:
    return SAMPLE.read_bytes()


def _lines(data: bytes) -> list[str]:
    return data.decode().splitlines()


def test_bronze_is_byte_for_byte_the_vendor_rows(tmp_path: Path, sample_bytes: bytes) -> None:
    result = ingest.ingest_local(SAMPLE, tmp_path)
    assert result.run == 1 and result.rows == 4
    assert result.files == (KEY.format(run=1),)
    # Same header (typo included), same values, same formatting (e.g. "235" not "235.0").
    assert _lines((tmp_path / KEY.format(run=1)).read_bytes()) == _lines(sample_bytes)


def test_bad_values_are_kept_in_bronze(tmp_path: Path, sample_bytes: bytes) -> None:
    src = tmp_path / "bad.csv"
    src.write_bytes(corrupt(sample_bytes, 1, "LowTradePrice", "-1"))
    result = ingest.ingest_local(src, tmp_path / "bronze")
    assert result.rows == 4
    assert "-1" in (tmp_path / "bronze" / result.files[0]).read_text()


def test_partitions_by_date_and_secid(tmp_path: Path, sample_bytes: bytes) -> None:
    data = corrupt(corrupt(sample_bytes, 3, "Date", "20260105"), 4, "SecId", "42")
    data = corrupt(data, 2, "Date", "../../etc")  # unsafe partition value
    result = ingest.ingest_bytes(data, "f.csv", "f.csv", LocalStore(tmp_path))
    assert sorted(result.files) == [
        "date=20260102/secid=42/run=1/f.csv",
        "date=20260102/secid=9899112/run=1/f.csv",
        "date=20260105/secid=9899112/run=1/f.csv",
        "date=__invalid__/secid=9899112/run=1/f.csv",
    ]


def test_identical_reupload_is_skipped(tmp_path: Path) -> None:
    ingest.ingest_local(SAMPLE, tmp_path)
    assert ingest.ingest_local(SAMPLE, tmp_path).skipped


def test_changed_reupload_creates_new_run(tmp_path: Path, sample_bytes: bytes) -> None:
    src = tmp_path / "sample_data.csv"
    bronze = tmp_path / "bronze"
    src.write_bytes(sample_bytes)
    ingest.ingest_local(src, bronze)

    src.write_bytes(corrupt(sample_bytes, 1, "Volume", "310"))
    second = ingest.ingest_local(src, bronze)
    assert second.run == 2
    assert (bronze / KEY.format(run=1)).exists()  # history kept
    assert "310" in (bronze / KEY.format(run=2)).read_text()

    runs = ingest.manifests(LocalStore(bronze))["sample_data.csv"]
    assert [m["run"] for m in runs] == [1, 2]
    assert runs[1]["files"] == [KEY.format(run=2)]


def test_gzip_source(tmp_path: Path, sample_bytes: bytes) -> None:
    src = tmp_path / "sample_data.csv.gz"
    src.write_bytes(gzip.compress(sample_bytes))
    result = ingest.ingest_local(src, tmp_path / "bronze")
    assert result.files == (KEY.format(run=1),)


def test_missing_partition_column_rejected(sample_bytes: bytes, tmp_path: Path) -> None:
    with pytest.raises(ingest.BronzeError, match="SecId"):
        ingest.ingest_bytes(
            sample_bytes.replace(b"SecId", b"Id", 1), "f.csv", "f.csv", LocalStore(tmp_path)
        )


def test_source_id() -> None:
    assert ingest.source_id_for("us-equity/2026/20260102.csv.gz", "us-equity/") == (
        "2026__20260102.csv"
    )


def test_ingest_new_files_s3(s3, settings: Settings, sample_bytes: bytes) -> None:
    s3.put_object(Bucket=settings.raw_bucket, Key="us-equity/2026/20260102.csv", Body=sample_bytes)
    s3.put_object(Bucket=settings.raw_bucket, Key="us-equity/README.txt", Body=b"ignore me")

    [first] = ingest.ingest_new_files(settings=settings, client=s3)
    assert first.run == 1
    bronze = S3Store(settings.curated_bucket, settings.bronze_prefix, client=s3)
    key = "date=20260102/secid=9899112/run=1/2026__20260102.csv"
    assert _lines(bronze.read(key)) == _lines(sample_bytes)
    manifest = json.loads(bronze.read("_manifests/2026__20260102.csv/run=1.json"))
    assert manifest["source"] == f"s3://{settings.raw_bucket}/us-equity/2026/20260102.csv"

    assert ingest.ingest_new_files(settings=settings, client=s3)[0].skipped

    s3.put_object(
        Bucket=settings.raw_bucket,
        Key="us-equity/2026/20260102.csv",
        Body=corrupt(sample_bytes, 1, "Volume", "310"),
    )
    assert ingest.ingest_new_files(settings=settings, client=s3)[0].run == 2
