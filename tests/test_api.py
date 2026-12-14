import datetime as dt
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from algoseek_pipeline import transform
from algoseek_pipeline.api import app, get_silver_store
from algoseek_pipeline.storage import LocalStore
from tests.test_volatility import D0, make_silver, random_ohlc

URL = "/securities/{}/volatility"


def _full_silver(minimal: pl.DataFrame) -> pl.DataFrame:
    """Pad the synthetic minute bars with the remaining silver columns."""
    return minimal.with_columns(
        FirstTradePrice=pl.col("FirstTradePriceAdjusted"),
        HighTradePrice=pl.col("HighTradePriceAdjusted"),
        LowTradePrice=pl.col("LowTradePriceAdjusted"),
        LastTradePrice=pl.col("LastTradePriceAdjusted"),
        VolumeWeightPrice=pl.col("LastTradePriceAdjusted"),
        VolumeWeightPriceAdjusted=pl.col("LastTradePriceAdjusted"),
        Volume=pl.col("VolumeAdjusted"),
        TotalTrades=pl.lit(1),
    ).select(transform.SILVER_COLUMNS)


@pytest.fixture
def silver_store(tmp_path: Path) -> LocalStore:
    meta = make_silver(random_ohlc(30, seed=1), sec_id=1, tickers=["FB"] * 10 + ["META"] * 20)
    aapl = make_silver(random_ohlc(30, seed=2), sec_id=2, tickers=["AAPL"] * 30)
    store = LocalStore(tmp_path / "silver")
    transform.write_silver(_full_silver(pl.concat([meta, aapl])), store)
    return store


@pytest.fixture
def client(silver_store: LocalStore) -> Iterator[TestClient]:
    app.dependency_overrides[get_silver_store] = lambda: silver_store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_volatility_matches_transform(client: TestClient, silver_store: LocalStore) -> None:
    start, end = D0 + dt.timedelta(days=5), D0 + dt.timedelta(days=20)
    r = client.get(
        URL.format("meta"),
        params={"start": str(start), "end": str(end), "lookback": 5, "strategy": "yang_zhang"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "META"
    assert body["strategy"] == "yang_zhang"
    assert body["lookback"] == 5 and body["annualized"] is True

    expected = transform.daily_volatility(
        transform.read_silver(silver_store), start, end, 5, "yang_zhang", tickers=["META"]
    )
    assert [p["date"] for p in body["points"]] == [str(d) for d in expected["Date"]]
    assert [p["volatility"] for p in body["points"]] == pytest.approx(
        expected["volatility"].to_list()
    )
    assert {p["sec_id"] for p in body["points"]} == {1}
    # FB-era days are part of META's history.
    assert body["points"][0]["ticker"] == "FB" and body["points"][-1]["ticker"] == "META"


def test_defaults_return_full_history_with_warmup_nulls(client: TestClient) -> None:
    points = client.get(URL.format("AAPL")).json()["points"]
    assert len(points) == 30
    # close_to_close, lookback 21: needs 22 closes.
    assert [p["volatility"] is None for p in points] == [True] * 21 + [False] * 9


def test_annualize_false(client: TestClient) -> None:
    on = client.get(URL.format("AAPL"), params={"lookback": 5}).json()["points"][-1]
    off = client.get(URL.format("AAPL"), params={"lookback": 5, "annualize": False}).json()
    assert on["volatility"] == pytest.approx(off["points"][-1]["volatility"] * 252**0.5)


def test_unknown_ticker_404(client: TestClient) -> None:
    r = client.get(URL.format("NOPE"))
    assert r.status_code == 404
    assert "NOPE" in r.json()["detail"]


def test_ticker_resolved_as_of_end(client: TestClient) -> None:
    # Before the rename the security was FB, so META has no data as of then.
    end = str(D0 + dt.timedelta(days=5))
    assert client.get(URL.format("META"), params={"end": end}).status_code == 404
    assert client.get(URL.format("FB"), params={"end": end}).status_code == 200


@pytest.mark.parametrize(
    "params",
    [
        {"strategy": "bogus"},
        {"lookback": 1},
        {"start": "2026-02-01", "end": "2026-01-01"},
        {"start": "not-a-date"},
    ],
)
def test_bad_params_422(client: TestClient, params: dict[str, object]) -> None:
    assert client.get(URL.format("META"), params=params).status_code == 422


def test_empty_silver_404(tmp_path: Path) -> None:
    app.dependency_overrides[get_silver_store] = lambda: LocalStore(tmp_path / "empty")
    try:
        assert TestClient(app).get(URL.format("META")).status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_read_silver_skips_partitions_after_end(silver_store: LocalStore) -> None:
    df = transform.read_silver(silver_store, end=D0 + dt.timedelta(days=2))
    assert df["Date"].max() == D0 + dt.timedelta(days=2)
