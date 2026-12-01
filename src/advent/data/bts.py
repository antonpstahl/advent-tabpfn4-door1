"""US BTS "Reporting Carrier On-Time Performance" -> prepared dataset (layout: advent.schema).

Implements the source contract of advent.data.get_source.

Config (`dataset` section), see configs/flights.yaml and configs/quick.yaml:
    source: bts
    train_months: {start: "2024-06", end: "2025-11"}   # inclusive, YYYY-MM
    test_months:  {start: "2025-12", end: "2025-12"}
    test_rows: 100000            # uniform sample of the test period (fixed seed), TEST_WEIGHT 1.0
    max_train_pool_rows: null    # optional uniform cap on the pool (small configs: quick.yaml)
                                 # (null for either of these two: keep every row)
    sample_seed: 0

Targets
    arr_delay_min  regression, float32; NaN for cancelled or diverted flights
    cancelled      classification, int8 0/1
Features: only information known before departure: schedule, carrier, airports, route, calendar,
distance to US holidays, congestion derived from the published schedule, and frequencies
computed on the TRAIN POOL ONLY. Never actual times, delays, taxi times, delay causes,
diversions or wheels-on/off.
time_col = "flight_date"; group_col = None; cluster_col = "flight_date" (delays on one day are
correlated, e.g. by weather).

Source: one zip per month (URL below; the month is not zero-padded) holding
"On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_<YYYY>_<M>.csv" and a readme.html.
The server throttles each connection to roughly 100-250 kB/s, so months download in parallel.

Feature details
    days_to_nearest_us_holiday  signed days to the nearest observed US federal holiday: negative
                                before it, positive after it; a tie goes to the upcoming holiday.
    *_sched_*                   counts over every flight in the schedule of that day, cancelled
                                ones included (the schedule is published in advance).
                                dest_sched_arrs_same_hour groups by the scheduled departure date.
    route_freq                  flights on the route in the train pool; 0 if the pool lacks it.
    categorical codes           sorted train-pool labels; -1 = missing or unseen in the pool.
Not used: Tail_Number (missing for many cancelled flights, so it leaks the target; aircraft are
swapped on the day) and the flight number (an arbitrary id; it only orders rows).
Row order: rows are sorted by the flight key with every other column read as a tie-breaker
before samples are drawn and ROW_IDs assigned, so the output never depends on the file order.
flight_date is stored as a TIMESTAMP (midnight): pandas reads it as datetime64, whereas a
parquet DATE would become an object column of Python dates.
"""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
from pandas.tseries.holiday import USFederalHolidayCalendar

from ..schema import (
    CATEGORIES_FILE,
    META_FILE,
    ROOT,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)
from .common import download as fetch
from .common import LeakageError, extract, verify_or_record

SOURCE = "bts"
PREP_VERSION = 1  # bump when prepare writes different data for the same params
URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
DOWNLOAD_WORKERS = 4
DUCKDB_CONFIG = {"memory_limit": "2GB"}  # spills to disk beyond; ~3.6 GB peak RSS at 11M rows

# The only CSV columns ever read, with explicit types (BTS names). Every other column, actual
# times, delays and their causes, taxi times, diversions and tail numbers included, stays on disk.
SOURCE_COLUMNS = {
    "FlightDate": "DATE",
    "Reporting_Airline": "VARCHAR",
    "Flight_Number_Reporting_Airline": "INTEGER",
    "Origin": "VARCHAR",
    "OriginState": "VARCHAR",
    "Dest": "VARCHAR",
    "DestState": "VARCHAR",
    "CRSDepTime": "SMALLINT",  # scheduled local time as hhmm
    "CRSArrTime": "SMALLINT",
    "CRSElapsedTime": "DOUBLE",
    "Distance": "DOUBLE",
    "ArrDelay": "DOUBLE",  # this and the next two: targets only
    "Cancelled": "DOUBLE",
    "Diverted": "DOUBLE",
}
FLIGHT_KEY = (
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
)
ORDER_KEY = [*FLIGHT_KEY, *(c for c in SOURCE_COLUMNS if c not in FLIGHT_KEY)]

# Features as DuckDB expressions over the source columns; the leakage check scans these.
NUMERIC_SQL = {
    "month": "month(FlightDate)",
    "day_of_month": "day(FlightDate)",
    "day_of_week": "isodow(FlightDate)",  # 1 = Monday
    "day_of_year": "dayofyear(FlightDate)",
    "days_to_nearest_us_holiday": "holiday_days",  # joined, see days_to_nearest_holiday
    "crs_dep_minute_of_day": "CRSDepTime // 100 * 60 + CRSDepTime % 100",
    "crs_arr_minute_of_day": "CRSArrTime // 100 * 60 + CRSArrTime % 100",
    "crs_elapsed_min": "CRSElapsedTime",
    "distance_mi": "Distance",
    "origin_sched_deps_same_hour": (
        "count(*) OVER (PARTITION BY FlightDate, Origin, CRSDepTime // 100)"
    ),
    "dest_sched_arrs_same_hour": "count(*) OVER (PARTITION BY FlightDate, Dest, CRSArrTime // 100)",
    "carrier_origin_sched_deps_same_day": (
        "count(*) OVER (PARTITION BY FlightDate, Reporting_Airline, Origin)"
    ),
}
CATEGORICAL_SQL = {  # label expressions; the int32 codes are built on the train pool
    "carrier": "Reporting_Airline",
    "origin": "Origin",
    "dest": "Dest",
    "route": "Origin || '-' || Dest",
    "origin_state": "OriginState",
    "dest_state": "DestState",
}
ROUTE_FREQ = "route_freq"
FEATURES = [*NUMERIC_SQL, ROUTE_FREQ, *CATEGORICAL_SQL]
TARGETS = {"arr_delay_min": "regression", "cancelled": "classification"}
TIME_COL = "flight_date"

# BTS columns no feature may use: known only after departure, the targets themselves, and the
# tail number (missing for many cancelled flights). Matched against every identifier in the SQL.
FORBIDDEN_SOURCES = re.compile(
    r"DepTime|ArrTime|FirstDepTime|Dep\w*Del\w*|Arr\w*Del\w*|\w+Delay|TaxiOut|TaxiIn|WheelsOff|"
    r"WheelsOn|TotalAddGTime|LongestAddGTime|Cancelled|CancellationCode|Div\w+|"
    r"ActualElapsedTime|AirTime|Tail_Number",
    re.IGNORECASE,
)


def months(span: dict[str, str]) -> list[tuple[int, int]]:
    """Every (year, month) from span["start"] to span["end"] (inclusive, "YYYY-MM")."""
    (y0, m0), (y1, m1) = (tuple(int(p) for p in span[k].split("-")) for k in ("start", "end"))
    first, last = y0 * 12 + m0 - 1, y1 * 12 + m1 - 1
    if last < first:
        raise ValueError(f"Month range ends before it starts: {span}")
    return [(i // 12, i % 12 + 1) for i in range(first, last + 1)]


def archive_url(year: int, month: int) -> str:
    return URL.format(year=year, month=month)


def archive_path(raw_dir: Path, year: int, month: int) -> Path:
    return Path(raw_dir) / archive_url(year, month).rsplit("/", 1)[1]


def download(params: dict, raw_dir: Path) -> list[Path]:
    """Fetch the archives of the train and test months (idempotent, checksummed)."""
    needed = sorted(set(months(params["train_months"]) + months(params["test_months"])))
    jobs = {archive_path(raw_dir, y, m): archive_url(y, m) for y, m in needed}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        # Checksums are verified afterwards, one at a time: threads never race on the sums file.
        list(pool.map(lambda job: fetch(job[1], job[0], verify=False), jobs.items()))
    for path in jobs:
        verify_or_record(path, SOURCE)
    return list(jobs)


def days_to_nearest_holiday(dates: np.ndarray) -> np.ndarray:
    """Signed days (int16) from each date to the nearest observed US federal holiday.

    Negative before the holiday, positive after it, 0 on it; a date midway between two holidays
    counts towards the upcoming one. Signed, because travel before and after a holiday differs.
    """
    days = np.asarray(dates, dtype="datetime64[D]")
    margin = np.timedelta64(400, "D")
    span = USFederalHolidayCalendar().holidays(str(days.min() - margin), str(days.max() + margin))
    holidays = span.values.astype("datetime64[D]")
    upcoming = np.searchsorted(holidays, days)  # first holiday on or after the date
    before = (days - holidays[upcoming]).astype(np.int64)  # <= 0
    after = (days - holidays[upcoming - 1]).astype(np.int64)  # > 0
    return np.where(-before <= after, before, after).astype(np.int16)


def forbidden_references(expressions: dict[str, str]) -> dict[str, list[str]]:
    """Feature -> the forbidden source columns its SQL uses; clean features are left out."""
    found = {}
    for feature, sql in expressions.items():
        names = {
            name for name in re.findall(r"[A-Za-z_]\w*", sql) if FORBIDDEN_SOURCES.fullmatch(name)
        }
        if names:
            found[feature] = sorted(names)
    return found


def uniform_sample(n_total: int, n: int | None, seed: int, stream: int) -> np.ndarray:
    """Positions of a uniform sample of n of n_total rows; all rows if n is None or >= n_total.

    `stream` keeps draws with the same seed independent: capping the pool never changes the
    test sample.
    """
    if n is None or n >= n_total:
        return np.arange(n_total, dtype=np.int64)
    return np.random.default_rng([seed, stream]).choice(n_total, size=n, replace=False)


def data_checks(
    con: duckdb.DuckDBPyConnection, table: str, categories: dict[str, list[str]]
) -> dict[str, bool]:
    """Leakage checks on an encoded table (output columns plus is_test); name -> passed.

    train_before_test      every train-pool date lies before every test date.
    train_only_statistics  every category occurs in the train pool, and route_freq equals the
                           number of pool rows with the same route code (0 for code -1).
    """
    (before,) = _one(
        con,
        f"SELECT max({TIME_COL}) FILTER (WHERE NOT is_test) "
        f"< min({TIME_COL}) FILTER (WHERE is_test) FROM {table}",
    )
    in_pool = " AND ".join(
        f"count(DISTINCT {col}) FILTER (WHERE {col} >= 0) = {len(labels)}"
        for col, labels in categories.items()
    )
    (categories_ok,) = _one(con, f"SELECT {in_pool} FROM {table} WHERE NOT is_test")
    (route_freq_ok,) = _one(
        con,
        f"WITH pool AS (SELECT route, count(*) AS n FROM {table} "
        f"WHERE NOT is_test AND route >= 0 GROUP BY route) "
        f"SELECT bool_and({ROUTE_FREQ} = coalesce(pool.n, 0)) "
        f"FROM {table} LEFT JOIN pool USING (route)",
    )
    return {
        "train_before_test": bool(before),
        "train_only_statistics": bool(categories_ok and route_freq_ok),
    }


def prepare(params: dict, raw_dir: Path, out_dir: Path, name: str) -> DatasetMeta:
    """Build train_pool/test parquet, categories.json and meta.json from the monthly archives."""
    train_months, test_months = months(params["train_months"]), months(params["test_months"])
    if test_months[0] <= train_months[-1]:
        raise ValueError(f"test_months must start after train_months end: {params}")
    offending = forbidden_references({**NUMERIC_SQL, **CATEGORICAL_SQL})
    checks = {"features_known_before_departure": not offending}
    _require(checks, offending)  # before any data is read

    archives = {ym: archive_path(raw_dir, *ym) for ym in train_months + test_months}
    source_files = [_source_file(path, archive_url(*ym)) for ym, path in archives.items()]
    seed = int(params.get("sample_seed", 0))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META_FILE).unlink(missing_ok=True)  # meta.json marks a finished preparation
    with (
        tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp-") as tmp,
        duckdb.connect(str(Path(tmp) / "bts.duckdb"), config=DUCKDB_CONFIG) as con,
    ):
        _load(con, archives, set(test_months), Path(tmp))
        notes = _filter_periods(con, train_months, test_months)
        _add_features(con)
        notes += _sample(con, params.get("max_train_pool_rows"), params.get("test_rows"), seed)
        categories = _encode(con)
        checks |= data_checks(con, "encoded", categories)
        _require(checks)
        _write(con, out_dir)
        summary = _summary(con, categories)

    meta = DatasetMeta(
        name=name,
        source=SOURCE,
        features=list(FEATURES),
        categorical=list(CATEGORICAL_SQL),
        targets=dict(TARGETS),
        time_col=TIME_COL,
        group_col=None,
        cluster_col=TIME_COL,
        train_pool_rows=summary["pool"]["rows"],
        test_rows=summary["test"]["rows"],
        train_period=summary["pool"]["period"],
        test_period=summary["test"]["period"],
        positive_rate={
            "cancelled": {
                "train_pool": summary["pool"]["cancelled"],
                "test_weighted": summary["test"]["cancelled"],
            }
        },
        source_files=source_files,
        leakage_checks=checks,
        params=params,
        prep_version=PREP_VERSION,
        notes=notes + summary["notes"],
    )
    (out_dir / CATEGORIES_FILE).write_text(json.dumps(categories, indent=1) + "\n")
    meta.save(out_dir / META_FILE)
    print(
        f"[bts] {name}: {meta.train_pool_rows:,} pool rows {meta.train_period}, "
        f"{meta.test_rows:,} test rows {meta.test_period}"
    )
    return meta


def _require(checks: dict[str, bool], detail: Any = None) -> None:
    failed = [check for check, passed in checks.items() if not passed]
    if failed:
        raise LeakageError(f"Leakage checks failed: {failed}" + (f" ({detail})" if detail else ""))


def _one(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> tuple:
    """The single row of a query result, fetched completely (DuckDB 2 requires that)."""
    [row] = con.execute(sql, params).fetchall()
    return row


def _source_file(path: Path, url: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; download the data first (advent data)")
    try:
        shown = str(path.resolve().relative_to(ROOT))
    except ValueError:
        shown = str(path)
    digest = verify_or_record(path, SOURCE)
    return {"url": url, "path": shown, "sha256": digest, "bytes": path.stat().st_size}


def _csv_member(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError(f"Expected one CSV in {zip_path}, found {names}")
    return names[0]


def _load(
    con: duckdb.DuckDBPyConnection,
    archives: dict[tuple[int, int], Path],
    test_months: set[tuple[int, int]],
    tmp: Path,
) -> None:
    """Read SOURCE_COLUMNS of every monthly CSV into the table `flights` (one month at a time)."""
    columns = ", ".join(f"{col} {kind}" for col, kind in SOURCE_COLUMNS.items())
    types = "{" + ", ".join(f"'{col}': '{kind}'" for col, kind in SOURCE_COLUMNS.items()) + "}"
    con.execute(f"CREATE TABLE flights ({columns}, is_test BOOLEAN)")
    for (year, month), path in sorted(archives.items()):
        [csv] = extract(path, tmp, members=[_csv_member(path)])
        (rows,) = _one(
            con,
            f"INSERT INTO flights SELECT {', '.join(SOURCE_COLUMNS)}, ? "
            f"FROM read_csv(?, header = true, types = {types})",
            [(year, month) in test_months, str(csv)],
        )
        csv.unlink()
        print(f"[bts] {year}-{month:02d}: {rows:,} flights")


def _bounds(span: list[tuple[int, int]]) -> tuple[date, date]:
    (y0, m0), (y1, m1) = span[0], span[-1]
    after = date(y1 + m1 // 12, m1 % 12 + 1, 1)
    return date(y0, m0, 1), after - timedelta(days=1)


def _filter_periods(
    con: duckdb.DuckDBPyConnection,
    train_months: list[tuple[int, int]],
    test_months: list[tuple[int, int]],
) -> list[str]:
    """Drop rows dated outside their period; describe both periods."""
    train, test = _bounds(train_months), _bounds(test_months)
    (dropped,) = _one(
        con,
        "DELETE FROM flights WHERE NOT coalesce(CASE WHEN is_test THEN FlightDate BETWEEN ? AND ? "
        "ELSE FlightDate BETWEEN ? AND ? END, false)",
        [*test, *train],
    )
    notes = [f"{dropped:,} rows dated outside their period (or without a date) dropped"]
    for flag, label, (first, last) in [(False, "Train", train), (True, "Test", test)]:
        n, cancelled, diverted, no_delay = _one(
            con,
            "SELECT count(*), count(*) FILTER (WHERE Cancelled = 1), "
            "count(*) FILTER (WHERE Diverted = 1), "
            "count(*) FILTER (WHERE Cancelled = 0 AND Diverted = 0 AND ArrDelay IS NULL) "
            "FROM flights WHERE is_test = ?",
            [flag],
        )
        notes.append(
            f"{label} period {first}..{last}: {n:,} flights; {cancelled:,} cancelled, "
            f"{diverted:,} diverted and {no_delay:,} other flights have no arrival delay "
            "(arr_delay_min NaN)"
        )
    return notes


def _add_features(con: duckdb.DuckDBPyConnection) -> None:
    """Features, targets and the within-period position of every flight (table `featured`)."""
    first, last = _one(con, "SELECT min(FlightDate), max(FlightDate) FROM flights")
    dates = np.arange(np.datetime64(first, "D"), np.datetime64(last, "D") + np.timedelta64(1, "D"))
    holidays = pa.table({"FlightDate": dates, "holiday_days": days_to_nearest_holiday(dates)})
    con.register("holidays", holidays)
    numeric = ", ".join(f"CAST({sql} AS FLOAT) AS {col}" for col, sql in NUMERIC_SQL.items())
    labels = ", ".join(f"{sql} AS {col}" for col, sql in CATEGORICAL_SQL.items())
    con.execute(
        f"""
        CREATE TABLE featured AS SELECT
            is_test,
            row_number() OVER (PARTITION BY is_test ORDER BY {", ".join(ORDER_KEY)}) - 1 AS pos,
            {numeric},
            {labels},
            CAST(CASE WHEN Cancelled = 0 AND Diverted = 0 THEN ArrDelay END AS FLOAT)
                AS arr_delay_min,
            CAST(Cancelled AS TINYINT) AS cancelled,
            CAST(FlightDate AS TIMESTAMP) AS {TIME_COL}
        FROM flights LEFT JOIN holidays USING (FlightDate)
        """
    )
    con.unregister("holidays")
    con.execute("DROP TABLE flights")


def _sample(
    con: duckdb.DuckDBPyConnection, pool_cap: int | None, test_rows: int | None, seed: int
) -> list[str]:
    """Keep the train pool (capped uniformly) and a uniform test sample (table `chosen`)."""
    n_train, n_test = _one(
        con,
        "SELECT count(*) FILTER (WHERE NOT is_test), count(*) FILTER (WHERE is_test) FROM featured",
    )
    if not (n_train and n_test):
        raise ValueError(f"No flights left: {n_train} in the train and {n_test} in the test months")
    train = uniform_sample(n_train, pool_cap, seed, stream=0)
    test = uniform_sample(n_test, test_rows, seed, stream=1)
    picks = pa.table(
        {
            "is_test": np.repeat([False, True], [len(train), len(test)]),
            "pos": np.concatenate([train, test]),
        }
    )
    con.register("picks", picks)
    con.execute(
        "CREATE TABLE chosen AS SELECT * FROM featured SEMI JOIN picks USING (is_test, pos)"
    )
    con.unregister("picks")
    con.execute("DROP TABLE featured")
    return [
        f"Train pool: {len(train):,} of {n_train:,} train-period flights"
        + (f" (uniform sample, seed {seed})" if len(train) < n_train else ""),
        f"Test set: {len(test):,} of {n_test:,} test-period flights"
        + (f" (uniform sample, seed {seed})" if len(test) < n_test else "")
        + f"; {TEST_WEIGHT} = 1.0",
    ]


def _encode(con: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    """Codes of the sorted pool labels, route_freq and ROW_IDs (table `encoded`); returns labels."""
    categories, codes, joins = {}, [], []
    for col in CATEGORICAL_SQL:
        con.execute(
            f"""
            CREATE TABLE codes_{col} AS
            SELECT label, CAST(row_number() OVER (ORDER BY label) - 1 AS INTEGER) AS code
            FROM (
                SELECT DISTINCT {col} AS label FROM chosen
                WHERE NOT is_test AND {col} IS NOT NULL
            )
            """
        )
        rows = con.execute(f"SELECT label FROM codes_{col} ORDER BY code").fetchall()
        categories[col] = [label for (label,) in rows]
        codes.append(f"coalesce(codes_{col}.code, -1) AS {col}")
        joins.append(f"LEFT JOIN codes_{col} ON codes_{col}.label = c.{col}")
    con.execute(
        f"""
        CREATE TABLE encoded AS
        WITH route_counts AS (
            SELECT route, count(*) AS n FROM chosen WHERE NOT is_test GROUP BY route
        )
        SELECT
            CAST(row_number() OVER (ORDER BY c.is_test, c.pos) - 1 AS BIGINT) AS {ROW_ID},
            {", ".join(f"c.{col}" for col in NUMERIC_SQL)},
            CAST(coalesce(route_counts.n, 0) AS FLOAT) AS {ROUTE_FREQ},
            {", ".join(codes)},
            {", ".join(f"c.{col}" for col in TARGETS)},
            c.{TIME_COL},
            c.is_test
        FROM chosen c
        {" ".join(joins)}
        LEFT JOIN route_counts ON route_counts.route = c.route
        """
    )
    con.execute("DROP TABLE chosen")
    return categories


def _write(con: duckdb.DuckDBPyConnection, out_dir: Path) -> None:
    columns = ", ".join([ROW_ID, *FEATURES, *TARGETS, TIME_COL])
    weight = f", CAST(1 AS FLOAT) AS {TEST_WEIGHT}"
    for file, where, extra in [
        (TRAIN_POOL_FILE, "NOT is_test", ""),
        (TEST_FILE, "is_test", weight),
    ]:
        path = str(out_dir / file).replace("'", "''")
        con.execute(
            f"COPY (SELECT {columns}{extra} FROM encoded WHERE {where} ORDER BY {ROW_ID}) "
            f"TO '{path}' (FORMAT parquet, COMPRESSION zstd)"
        )


def _summary(con: duckdb.DuckDBPyConnection, categories: dict[str, list[str]]) -> dict[str, Any]:
    """Rows, period and cancellation rate of pool and test; notes on unseen and missing values."""
    summary: dict[str, Any] = {}
    for part, flag in [("pool", False), ("test", True)]:
        rows, first, last, cancelled = _one(
            con,
            f"SELECT count(*), min({TIME_COL})::DATE, max({TIME_COL})::DATE, avg(cancelled) "
            "FROM encoded WHERE is_test = ?",
            [flag],
        )
        period = [first.isoformat(), last.isoformat()]
        summary[part] = {"rows": rows, "period": period, "cancelled": cancelled}
    unseen = _one(
        con,
        "SELECT "
        + ", ".join(f"count(*) FILTER (WHERE {c} = -1)" for c in categories)
        + " FROM encoded WHERE is_test",
    )
    missing = _one(
        con, "SELECT " + ", ".join(f"count(*) - count({c})" for c in NUMERIC_SQL) + " FROM encoded"
    )
    summary["notes"] = [
        "Test rows whose label is missing or unseen in the pool (code -1, route_freq 0 for "
        "routes): " + ", ".join(f"{c} {n:,}" for c, n in zip(categories, unseen, strict=True)),
        "Missing numeric feature values: "
        + (
            ", ".join(f"{c} {n:,}" for c, n in zip(NUMERIC_SQL, missing, strict=True) if n)
            or "none"
        ),
    ]
    return summary
