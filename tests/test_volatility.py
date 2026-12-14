import datetime as dt
import math
import random
import statistics as st

import polars as pl
import pytest

from algoseek_pipeline import ingest, transform
from algoseek_pipeline.transform import VolatilityStrategy as VS
from tests.helpers import SAMPLE

D0 = dt.date(2026, 1, 1)


def make_silver(
    ohlc: list[tuple[float, float, float, float]], sec_id: int = 1, tickers: list[str] | None = None
) -> pl.DataFrame:
    """Two minute bars per day whose daily OHLC aggregates exactly to the given values."""
    rows = []
    for i, (o, h, lo, c) in enumerate(ohlc):
        m = (h + lo) / 2
        ticker = tickers[i] if tickers else "META"
        for t, first, high, low, last in [
            (dt.time(9, 30), o, h, min(o, m), m),
            (dt.time(9, 31), m, max(m, c), lo, c),
        ]:
            rows.append(
                {
                    "SecId": sec_id,
                    "Date": D0 + dt.timedelta(days=i),
                    "Ticker": ticker,
                    "TimeBarStart": t,
                    "FirstTradePriceAdjusted": first,
                    "HighTradePriceAdjusted": high,
                    "LowTradePriceAdjusted": low,
                    "LastTradePriceAdjusted": last,
                    "VolumeAdjusted": 100,
                }
            )
    return pl.DataFrame(rows)


def random_ohlc(n: int, seed: int = 0) -> list[tuple[float, float, float, float]]:
    rng = random.Random(seed)
    out, close = [], 100.0
    for _ in range(n):
        o = close * math.exp(rng.gauss(0, 0.01))
        c = o * math.exp(rng.gauss(0, 0.02))
        h = max(o, c) * math.exp(abs(rng.gauss(0, 0.01)))
        lo = min(o, c) * math.exp(-abs(rng.gauss(0, 0.01)))
        out.append((o, h, lo, c))
        close = c
    return out


def reference(strategy: VS, bars: list[tuple[float, float, float, float]], i: int, n: int) -> float:
    """Textbook formulas, un-annualised, for the window of n days ending at day i."""
    w = range(i - n + 1, i + 1)
    ln = math.log
    match strategy:
        case VS.CLOSE_TO_CLOSE:
            return st.stdev(ln(bars[j][3] / bars[j - 1][3]) for j in w)
        case VS.PARKINSON:
            return math.sqrt(st.mean(ln(bars[j][1] / bars[j][2]) ** 2 for j in w) / (4 * ln(2)))
        case VS.GARMAN_KLASS:
            return math.sqrt(
                st.mean(
                    0.5 * ln(h / lo) ** 2 - (2 * ln(2) - 1) * ln(c / o) ** 2
                    for o, h, lo, c in (bars[j] for j in w)
                )
            )
        case VS.ROGERS_SATCHELL:
            return math.sqrt(st.mean(_rs(*bars[j]) for j in w))
        case VS.YANG_ZHANG:
            k = 0.34 / (1.34 + (n + 1) / (n - 1))
            var_o = st.variance(ln(bars[j][0] / bars[j - 1][3]) for j in w)
            var_c = st.variance(ln(bars[j][3] / bars[j][0]) for j in w)
            return math.sqrt(var_o + k * var_c + (1 - k) * st.mean(_rs(*bars[j]) for j in w))
        case VS.REALIZED:

            def rv(o: float, h: float, lo: float, c: float) -> float:
                m = (h + lo) / 2  # path through the two synthetic minute bars: o -> m -> c
                return ln(m / o) ** 2 + ln(c / m) ** 2

            return math.sqrt(st.mean(rv(*bars[j]) for j in w))
    raise AssertionError(strategy)


def _rs(o: float, h: float, lo: float, c: float) -> float:
    ln = math.log
    return ln(h / c) * ln(h / o) + ln(lo / c) * ln(lo / o)


def test_daily_bars_from_sample() -> None:
    silver = transform.clean(ingest.read_raw(SAMPLE.read_bytes()))
    bar = transform.daily_bars(silver).collect().row(0, named=True)
    assert (bar["open"], bar["high"], bar["low"], bar["close"]) == (235, 235, 227.055, 227.055)
    assert bar["volume"] == 30 + 253 + 367 + 100
    closes = [229.3, 228.5658, 227.6058, 227.055]
    expected_rv = math.log(229.3 / 235) ** 2 + sum(
        math.log(b / a) ** 2 for a, b in zip(closes, closes[1:], strict=False)
    )
    assert bar["realized_var"] == pytest.approx(expected_rv)


@pytest.mark.parametrize("strategy", list(VS))
def test_strategies_match_reference(strategy: VS) -> None:
    bars, n = random_ohlc(40), 10
    start, end = D0 + dt.timedelta(days=20), D0 + dt.timedelta(days=39)
    out = transform.daily_volatility(
        make_silver(bars), start, end, lookback=n, strategy=strategy, annualize=False
    )
    assert out.height == 20
    for row in out.iter_rows(named=True):
        i = (row["Date"] - D0).days
        assert row["volatility"] == pytest.approx(reference(strategy, bars, i, n), rel=1e-9)


def test_strategy_accepts_string() -> None:
    bars = random_ohlc(15)
    a = transform.daily_volatility(
        make_silver(bars), D0, D0 + dt.timedelta(days=14), 5, "parkinson"
    )
    b = transform.daily_volatility(
        make_silver(bars), D0, D0 + dt.timedelta(days=14), 5, VS.PARKINSON
    )
    assert a.equals(b)


def test_annualization() -> None:
    silver, end = make_silver(random_ohlc(30)), D0 + dt.timedelta(days=29)
    raw = transform.daily_volatility(silver, end, end, 10, annualize=False)["volatility"][0]
    ann = transform.daily_volatility(silver, end, end, 10)["volatility"][0]
    assert ann == pytest.approx(raw * math.sqrt(252))


def test_warmup_uses_history_before_start() -> None:
    silver = make_silver(random_ohlc(30))
    # close-to-close with lookback 5 needs 6 closes: first value on day index 5.
    out = transform.daily_volatility(silver, D0, D0 + dt.timedelta(days=29), lookback=5)
    assert out["volatility"].is_null().to_list() == [True] * 5 + [False] * 25

    # Starting later, the first day in range already has a full window from earlier data.
    later = transform.daily_volatility(
        silver, D0 + dt.timedelta(days=10), D0 + dt.timedelta(days=12), 5
    )
    assert later["volatility"].null_count() == 0
    assert later["Date"].to_list() == [D0 + dt.timedelta(days=d) for d in (10, 11, 12)]


def test_data_after_end_is_ignored() -> None:
    bars = random_ohlc(30)
    end = D0 + dt.timedelta(days=19)
    full = transform.daily_volatility(make_silver(bars), D0, end, 5)
    truncated = transform.daily_volatility(make_silver(bars[:20]), D0, end, 5)
    assert full.equals(truncated)


def test_constant_price_has_zero_volatility() -> None:
    silver = make_silver([(50.0, 50.0, 50.0, 50.0)] * 10)
    out = transform.daily_volatility(
        silver, D0 + dt.timedelta(days=9), D0 + dt.timedelta(days=9), 5
    )
    assert out["volatility"][0] == 0


def test_ticker_filter_follows_secid_through_rename() -> None:
    meta = make_silver(random_ohlc(10, seed=1), sec_id=1, tickers=["FB"] * 5 + ["META"] * 5)
    other = make_silver(random_ohlc(10, seed=2), sec_id=2, tickers=["AAPL"] * 10)
    silver = pl.concat([meta, other])
    end = D0 + dt.timedelta(days=9)

    out = transform.daily_volatility(silver, D0, end, 3, tickers=["meta"])
    assert out["SecId"].unique().to_list() == [1]
    assert out["Ticker"].to_list() == ["FB"] * 5 + ["META"] * 5

    # As of a date before the rename, the security is known as FB, not META.
    before = D0 + dt.timedelta(days=4)
    assert transform.daily_volatility(silver, D0, before, 3, tickers=["META"]).is_empty()
    assert transform.daily_volatility(silver, D0, before, 3, tickers=["FB"]).height == 5

    both = transform.daily_volatility(silver, D0, end, 3)
    assert sorted(both["SecId"].unique().to_list()) == [1, 2]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"start": D0 + dt.timedelta(days=1), "end": D0}, "after end"),
        ({"lookback": 1}, "at least 2"),
        ({"strategy": "nope"}, "nope"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, object], message: str) -> None:
    args: dict[str, object] = {"start": D0, "end": D0, "lookback": 5, "strategy": "close_to_close"}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        transform.daily_volatility(make_silver(random_ohlc(5)), **args)  # type: ignore[arg-type]
