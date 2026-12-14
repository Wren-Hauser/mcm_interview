"""Stage 2 (silver) and beyond: bronze -> cleaned, typed, validated data -> derived datasets.

Silver reads the latest committed run of every vendor file from bronze, then:
- applies an explicit schema (no inference); Date / TimeBarStart parsed to date / time
- fixes the vendor's misspelt column (VolumeWeightPpticeAdjusted -> VolumeWeightPriceAdjusted)
- adds lineage: _source_file, _run, _ingested_at (taken from the bronze manifest)
- validates; a failing batch is rejected whole, never half-loaded

Gold: daily_volatility() turns silver minute bars into daily adjusted OHLC bars and a rolling
volatility series per security, with a choice of estimator (VolatilityStrategy).
"""

import datetime as dt
import io
import math
import re
from collections.abc import Sequence
from enum import StrEnum

import polars as pl

from algoseek_pipeline.ingest import manifests
from algoseek_pipeline.storage import Store

# Vendor schema exactly as delivered (column order and spelling included).
VENDOR_SCHEMA: dict[str, pl.DataType] = {
    "SecId": pl.Int64(),
    "Date": pl.String(),  # YYYYMMDD
    "Ticker": pl.String(),
    "TimeBarStart": pl.String(),  # HH:MM
    "FirstTradePrice": pl.Float64(),
    "HighTradePrice": pl.Float64(),
    "LowTradePrice": pl.Float64(),
    "LastTradePrice": pl.Float64(),
    "VolumeWeightPrice": pl.Float64(),
    "Volume": pl.Int64(),
    "TotalTrades": pl.Int64(),
    "FirstTradePriceAdjusted": pl.Float64(),
    "HighTradePriceAdjusted": pl.Float64(),
    "LowTradePriceAdjusted": pl.Float64(),
    "LastTradePriceAdjusted": pl.Float64(),
    "VolumeWeightPpticeAdjusted": pl.Float64(),  # sic: vendor typo, renamed below
    "VolumeAdjusted": pl.Int64(),
}

COLUMN_RENAMES = {"VolumeWeightPpticeAdjusted": "VolumeWeightPriceAdjusted"}
SILVER_COLUMNS = [COLUMN_RENAMES.get(c, c) for c in VENDOR_SCHEMA]

KEY_COLUMNS = ["SecId", "Date", "TimeBarStart"]

PRICE_TRIPLES = [  # (low, high, [prices that must lie between them])
    ("LowTradePrice", "HighTradePrice", ["FirstTradePrice", "LastTradePrice"]),
    (
        "LowTradePriceAdjusted",
        "HighTradePriceAdjusted",
        ["FirstTradePriceAdjusted", "LastTradePriceAdjusted"],
    ),
]


class ValidationError(ValueError):
    """The data failed validation and must not be loaded into silver."""


def read_bronze_latest(bronze: Store) -> pl.DataFrame:
    """Raw (all-string) rows from the latest committed run of every source file, plus lineage."""
    frames = []
    for source_id, runs in manifests(bronze).items():
        latest = runs[-1]
        for key in latest["files"]:
            frames.append(
                pl.read_csv(
                    io.BytesIO(bronze.read(key)),
                    infer_schema=False,
                    empty_string_is_null=False,
                ).with_columns(
                    pl.lit(source_id).alias("_source_file"),
                    pl.lit(latest["run"]).alias("_run"),
                    pl.lit(latest["ingested_at"]).alias("_ingested_at"),
                )
            )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


def clean(raw: pl.DataFrame) -> pl.DataFrame:
    """All-string vendor rows -> typed, normalised silver rows.

    Values that fail to parse become null, which validate() then reports.
    """
    missing = [c for c in VENDOR_SCHEMA if c not in raw.columns]
    if missing:
        raise ValidationError(f"missing vendor columns: {missing}")
    lineage = [c for c in raw.columns if c.startswith("_")]

    def blank_to_null(c: str) -> pl.Expr:
        s = pl.col(c).str.strip_chars()
        return pl.when(s == "").then(None).otherwise(s)

    return (
        raw.select(
            *(blank_to_null(c).cast(t, strict=False).alias(c) for c, t in VENDOR_SCHEMA.items()),
            *lineage,
        )
        .with_columns(
            pl.col("Date").str.strptime(pl.Date, "%Y%m%d", strict=False),
            pl.col("TimeBarStart").str.strptime(pl.Time, "%H:%M", strict=False),
            pl.col("_ingested_at").str.to_datetime(time_zone="UTC")
            if "_ingested_at" in lineage
            else pl.lit(None),
        )
        .rename(COLUMN_RENAMES)
        .select(SILVER_COLUMNS + lineage)
    )


def validate(df: pl.DataFrame) -> pl.DataFrame:
    """Raise ValidationError listing every failed check; return df unchanged if all pass."""
    if df.is_empty():
        raise ValidationError("no rows")

    problems: list[str] = []

    def check(name: str, bad: pl.Expr) -> None:
        n = df.select(bad.sum()).item()
        if n:
            problems.append(f"{name}: {n} row(s)")

    check("null or unparseable values", pl.any_horizontal(pl.col(SILVER_COLUMNS).is_null()))
    check("duplicate (SecId, Date, TimeBarStart)", pl.struct(KEY_COLUMNS).is_duplicated())

    price_cols = [c for c in SILVER_COLUMNS if "Price" in c]
    check("non-positive price", pl.any_horizontal(pl.col(price_cols) <= 0))
    volume_cols = ["Volume", "VolumeAdjusted", "TotalTrades"]
    check("negative volume/trades", pl.any_horizontal(pl.col(volume_cols) < 0))

    for low, high, inner in PRICE_TRIPLES:
        check(f"{low} > {high}", pl.col(low) > pl.col(high))
        for c in inner:
            check(f"{c} outside [{low}, {high}]", ~pl.col(c).is_between(pl.col(low), pl.col(high)))

    check(
        "SecId maps to >1 Ticker on a date", pl.col("Ticker").n_unique().over("SecId", "Date") > 1
    )

    if problems:
        raise ValidationError("; ".join(problems))
    return df


def build_silver(bronze: Store) -> pl.DataFrame:
    """Latest bronze runs -> cleaned and validated silver minute bars."""
    return validate(clean(read_bronze_latest(bronze)))


SILVER_FILE = "minute_bars.csv"


def silver_key(date: dt.date, secid: int) -> str:
    return f"date={date:%Y%m%d}/secid={secid}/{SILVER_FILE}"


def write_silver(df: pl.DataFrame, silver: Store) -> list[str]:
    """Write validated silver rows as date=YYYYMMDD/secid=N/minute_bars.csv, one file per pair.

    A full rebuild: every partition is overwritten, and partitions no longer present in df
    (e.g. a re-uploaded vendor file dropped a security) are deleted.
    """
    df = df.sort(KEY_COLUMNS)
    written = []
    for (date, secid), part in sorted(df.partition_by("Date", "SecId", as_dict=True).items()):
        key = silver_key(date, secid)
        csv = part.write_csv(
            date_format="%Y-%m-%d",
            time_format="%H:%M:%S",
            datetime_format="%Y-%m-%dT%H:%M:%S%.6f%z",
        )
        silver.write(key, csv.encode())
        written.append(key)

    keep = set(written)
    for key in list(silver.list()):
        if key.endswith(SILVER_FILE) and key not in keep:
            silver.delete(key)
    return written


_SILVER_DATE = re.compile(r"(?:^|/)date=(\d{8})/")


def read_silver(silver: Store, end: dt.date | None = None) -> pl.DataFrame:
    """Read silver CSVs back with their proper types.

    With `end`, partitions dated after it are skipped without being read.
    """
    frames = []
    for key in silver.list():
        if not key.endswith(SILVER_FILE):
            continue
        m = _SILVER_DATE.search(key)
        if end and m and dt.datetime.strptime(m.group(1), "%Y%m%d").date() > end:
            continue
        frames.append(pl.read_csv(io.BytesIO(silver.read(key)), try_parse_dates=True))
    return pl.concat(frames) if frames else pl.DataFrame()


def run_silver(bronze: Store, silver: Store) -> list[str]:
    """Bronze -> silver end to end. Nothing is written if validation fails."""
    return write_silver(build_silver(bronze), silver)


# --------------------------------------------------------------------------------------------
# Gold: daily volatility
# --------------------------------------------------------------------------------------------

TRADING_DAYS_PER_YEAR = 252


class VolatilityStrategy(StrEnum):
    """Estimator used for daily volatility. All use split-adjusted prices.

    close_to_close   sample std of daily log close-to-close returns (the textbook default)
    parkinson        high/low range; efficient, but ignores overnight gaps and drift
    garman_klass     open/high/low/close; ignores overnight gaps
    rogers_satchell  open/high/low/close; robust to drift, ignores overnight gaps
    yang_zhang       overnight + open-to-close + Rogers-Satchell; handles gaps and drift
    realized         sum of squared intraday minute-bar log returns (uses the minute data)
    """

    CLOSE_TO_CLOSE = "close_to_close"
    PARKINSON = "parkinson"
    GARMAN_KLASS = "garman_klass"
    ROGERS_SATCHELL = "rogers_satchell"
    YANG_ZHANG = "yang_zhang"
    REALIZED = "realized"


def daily_bars(silver: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    """Silver minute bars -> one adjusted OHLC bar per (SecId, Date), plus realized variance.

    realized_var is the sum of squared log returns across the day's minute bars, starting
    from the day's first trade (so the first bar's own open->close move is included).
    """
    log_last = pl.col("LastTradePriceAdjusted").log()
    prev_log_last = log_last.shift(1).over("SecId", "Date")
    minute_ret = log_last - prev_log_last.fill_null(pl.col("FirstTradePriceAdjusted").log())
    return (
        silver.lazy()
        .sort("SecId", "Date", "TimeBarStart")
        .with_columns(minute_ret.alias("_minute_ret"))
        .group_by("SecId", "Date", maintain_order=True)
        .agg(
            pl.col("Ticker").last(),
            pl.col("FirstTradePriceAdjusted").first().alias("open"),
            pl.col("HighTradePriceAdjusted").max().alias("high"),
            pl.col("LowTradePriceAdjusted").min().alias("low"),
            pl.col("LastTradePriceAdjusted").last().alias("close"),
            pl.col("VolumeAdjusted").sum().alias("volume"),
            (pl.col("_minute_ret") ** 2).sum().alias("realized_var"),
        )
    )


def _volatility_expr(strategy: VolatilityStrategy, n: int) -> pl.Expr:
    """Un-annualised daily volatility over the trailing n trading days, per SecId.

    Expects daily bars sorted by (SecId, Date) with a prev_close column. A window with fewer
    than n usable observations yields null rather than a noisy estimate.
    """

    def mean(e: pl.Expr) -> pl.Expr:
        return e.rolling_mean(n, min_samples=n).over("SecId")

    def var(e: pl.Expr) -> pl.Expr:
        return e.rolling_var(n, min_samples=n).over("SecId")

    o, h, lo, c = pl.col("open"), pl.col("high"), pl.col("low"), pl.col("close")
    hl = (h / lo).log()
    co = (c / o).log()
    rs = (h / c).log() * (h / o).log() + (lo / c).log() * (lo / o).log()

    match strategy:
        case VolatilityStrategy.CLOSE_TO_CLOSE:
            return var((c / pl.col("prev_close")).log()).sqrt()
        case VolatilityStrategy.PARKINSON:
            return mean(hl**2 / (4 * math.log(2))).sqrt()
        case VolatilityStrategy.GARMAN_KLASS:
            return mean(0.5 * hl**2 - (2 * math.log(2) - 1) * co**2).sqrt()
        case VolatilityStrategy.ROGERS_SATCHELL:
            return mean(rs).sqrt()
        case VolatilityStrategy.YANG_ZHANG:
            k = 0.34 / (1.34 + (n + 1) / (n - 1))
            overnight = (o / pl.col("prev_close")).log()
            return (var(overnight) + k * var(co) + (1 - k) * mean(rs)).sqrt()
        case VolatilityStrategy.REALIZED:
            return mean(pl.col("realized_var")).sqrt()


def daily_volatility(
    silver: pl.LazyFrame | pl.DataFrame,
    start: dt.date,
    end: dt.date,
    lookback: int = 21,
    strategy: VolatilityStrategy | str = VolatilityStrategy.CLOSE_TO_CLOSE,
    *,
    tickers: Sequence[str] | None = None,
    annualize: bool = True,
) -> pl.DataFrame:
    """Daily volatility time series per security for dates in [start, end].

    Each day's value uses the `lookback` trading days ending on (and including) that day, so
    history before `start` is used to warm up the window. Days without a full window of
    history are null. `lookback` counts trading days the security actually traded.

    `tickers` filters by each security's ticker as of its last date on or before `end`, and
    returns that security's whole history, including dates when it traded under an older
    ticker (e.g. asking for META also returns its FB-era days, matched via SecId).

    Returns columns: SecId, Ticker (as traded that day), Date, volatility.
    """
    strategy = VolatilityStrategy(strategy)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if lookback < 2:
        raise ValueError("lookback must be at least 2 trading days")

    bars = daily_bars(silver).filter(pl.col("Date") <= end)

    if tickers is not None:
        wanted = [t.upper() for t in tickers]
        current = bars.group_by("SecId").agg(pl.col("Ticker").sort_by("Date").last())
        sec_ids = current.filter(pl.col("Ticker").is_in(wanted)).select("SecId")
        bars = bars.join(sec_ids, on="SecId", how="semi")

    vol = _volatility_expr(strategy, lookback)
    if annualize:
        vol = vol * math.sqrt(TRADING_DAYS_PER_YEAR)

    return (
        bars.sort("SecId", "Date")
        .with_columns(pl.col("close").shift(1).over("SecId").alias("prev_close"))
        .with_columns(vol.alias("volatility"))
        .filter(pl.col("Date").is_between(start, end))
        .select("SecId", "Ticker", "Date", "volatility")
        .collect()
    )
