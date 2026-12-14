from datetime import date, time
from pathlib import Path

import polars as pl
import pytest

from algoseek_pipeline import ingest, transform
from algoseek_pipeline.storage import LocalStore
from tests.helpers import SAMPLE, corrupt


@pytest.fixture
def sample_bytes() -> bytes:
    return SAMPLE.read_bytes()


def _raw(data: bytes) -> pl.DataFrame:
    return ingest.read_raw(data)


def test_clean_types_and_rename(sample_bytes: bytes) -> None:
    df = transform.clean(_raw(sample_bytes))
    assert df.height == 4
    assert df.schema["Date"] == pl.Date
    assert df.schema["TimeBarStart"] == pl.Time
    assert df.schema["FirstTradePrice"] == pl.Float64
    assert "VolumeWeightPriceAdjusted" in df.columns
    assert "VolumeWeightPpticeAdjusted" not in df.columns
    first = df.row(0, named=True)
    assert first["Date"] == date(2026, 1, 2)
    assert first["TimeBarStart"] == time(9, 30)


def test_clean_rejects_missing_columns(sample_bytes: bytes) -> None:
    with pytest.raises(transform.ValidationError, match="VolumeAdjusted"):
        transform.clean(_raw(sample_bytes).drop("VolumeAdjusted"))


def test_sample_validates(sample_bytes: bytes) -> None:
    transform.validate(transform.clean(_raw(sample_bytes)))


@pytest.mark.parametrize(
    ("row", "col", "value", "message"),
    [
        (1, "LastTradePrice", "", "null or unparseable"),
        (1, "LastTradePrice", "abc", "null or unparseable"),
        (1, "Date", "2026-01-02", "null or unparseable"),
        (1, "LowTradePrice", "-1", "non-positive price"),
        (1, "HighTradePrice", "1", "HighTradePrice"),
        (2, "Volume", "-5", "negative volume"),
        (2, "TimeBarStart", "09:30", "duplicate"),
        (2, "Ticker", "FB", "maps to >1 Ticker"),
    ],
)
def test_validate_rejects(
    sample_bytes: bytes, row: int, col: str, value: str, message: str
) -> None:
    df = transform.clean(_raw(corrupt(sample_bytes, row, col, value)))
    with pytest.raises(transform.ValidationError, match=message):
        transform.validate(df)


def test_build_silver_uses_latest_run(tmp_path: Path, sample_bytes: bytes) -> None:
    src = tmp_path / "sample_data.csv"
    bronze_dir = tmp_path / "bronze"
    src.write_bytes(corrupt(sample_bytes, 1, "LowTradePrice", "-1"))  # bad first delivery
    ingest.ingest_local(src, bronze_dir)
    with pytest.raises(transform.ValidationError):
        transform.build_silver(LocalStore(bronze_dir))

    src.write_bytes(sample_bytes)  # vendor re-uploads a corrected file
    ingest.ingest_local(src, bronze_dir)
    silver = transform.build_silver(LocalStore(bronze_dir))
    assert silver.height == 4
    assert silver["_run"].unique().to_list() == [2]
    assert silver["_source_file"].unique().to_list() == ["sample_data.csv"]
    assert silver.schema["_ingested_at"] == pl.Datetime("us", "UTC")


def test_build_silver_ignores_uncommitted_runs(tmp_path: Path) -> None:
    ingest.ingest_local(SAMPLE, tmp_path)
    store = LocalStore(tmp_path)
    # Partition file from a crashed run (no manifest) must not be read.
    store.write("date=20260102/secid=9899112/run=2/sample_data.csv", b"garbage\n")
    assert transform.build_silver(store)["_run"].unique().to_list() == [1]


def test_write_silver_partitions_and_roundtrip(tmp_path: Path, sample_bytes: bytes) -> None:
    bronze, silver = LocalStore(tmp_path / "bronze"), LocalStore(tmp_path / "silver")
    data = corrupt(corrupt(sample_bytes, 3, "Date", "20260105"), 4, "Date", "20260105")
    ingest.ingest_bytes(data, "f.csv", "f.csv", bronze)

    keys = transform.run_silver(bronze, silver)
    assert keys == [
        "date=20260102/secid=9899112/minute_bars.csv",
        "date=20260105/secid=9899112/minute_bars.csv",
    ]
    text = silver.read(keys[0]).decode()
    assert text.splitlines()[0].split(",")[:4] == ["SecId", "Date", "Ticker", "TimeBarStart"]
    assert "VolumeWeightPriceAdjusted" in text
    assert "9899112,2026-01-02,META,09:30:00," in text

    back = transform.read_silver(silver)
    assert back.height == 4
    assert back.schema["Date"] == pl.Date
    assert back.schema["TimeBarStart"] == pl.Time
    assert back.schema["_ingested_at"] == pl.Datetime("us", "UTC")


def test_write_silver_removes_stale_partitions(tmp_path: Path, sample_bytes: bytes) -> None:
    src, bronze, silver = tmp_path / "f.csv", tmp_path / "bronze", LocalStore(tmp_path / "silver")
    src.write_bytes(corrupt(corrupt(sample_bytes, 3, "Date", "20260105"), 4, "Date", "20260105"))
    ingest.ingest_local(src, bronze)
    assert len(transform.run_silver(LocalStore(bronze), silver)) == 2

    src.write_bytes(sample_bytes)  # re-upload: everything is 20260102 now
    ingest.ingest_local(src, bronze)
    transform.run_silver(LocalStore(bronze), silver)
    assert list(silver.list()) == ["date=20260102/secid=9899112/minute_bars.csv"]


def test_failed_validation_writes_nothing(tmp_path: Path, sample_bytes: bytes) -> None:
    bronze, silver = LocalStore(tmp_path / "bronze"), LocalStore(tmp_path / "silver")
    ingest.ingest_bytes(corrupt(sample_bytes, 1, "Volume", "-1"), "f.csv", "f.csv", bronze)
    with pytest.raises(transform.ValidationError):
        transform.run_silver(bronze, silver)
    assert list(silver.list()) == []


def test_run_silver_s3(s3, settings, sample_bytes: bytes) -> None:
    from algoseek_pipeline.storage import S3Store

    bronze = S3Store(settings.curated_bucket, settings.bronze_prefix, client=s3)
    silver = S3Store(settings.curated_bucket, settings.silver_prefix, client=s3)
    ingest.ingest_bytes(sample_bytes, "f.csv", "f.csv", bronze)
    assert transform.run_silver(bronze, silver) == ["date=20260102/secid=9899112/minute_bars.csv"]
    assert transform.read_silver(silver).height == 4
