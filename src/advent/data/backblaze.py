"""Backblaze Drive Stats (daily SMART telemetry) -> prepared dataset (layout: advent.schema).

Implements the source contract of advent.data.get_source.

Source: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (terms: cite
Backblaze as the source; the data itself may not be sold). One zip archive per quarter
(ARCHIVE_URL) holding one CSV per day, YYYY-MM-DD.csv, at the archive root or in a
data_Q<q>_<yyyy>/ folder (both occur). One row per drive and day: date, serial_number, model,
capacity_bytes, failure (1 on the last day of a drive that failed), location columns such as
datacenter (since Q3 2023), then smart_<id>_normalized and smart_<id>_raw. The column set changes
between quarters, so the files are read with union_by_name and absent columns become NULL.

Config (`dataset` section), see configs/backblaze.yaml:
    source: backblaze
    quarters: ["2026Q2", "2026Q3"]          # quarterly archives to download
    train_window: {start: "...", end: "..."}  # inclusive ISO dates
    test_window:  {start: "...", end: "..."}  # must start after train_window.end + horizon_days
    horizon_days: 30                # label: the drive fails within the next horizon_days days
    test_serial_fraction: 0.2       # serials in the lowest hash buckets are test-only, rest train
    test_negatives: 100000          # uniform sample of negative test rows; ALL positive test
                                    # rows are kept; TEST_WEIGHT undoes the negative subsampling
    smart_attributes: [5, 187, 188, 197, 198, ...]  # raw SMART values to use as features
    smart_deltas: {days: 7, attributes: [5, 187, 188, 197, 198]}  # change over the past `days`
    min_coverage: 0.2               # drop SMART features non-null in < 20% of train-pool rows
    sample_seed: 0
prepare reads the days from train_window.start - smart_deltas.days to test_window.end +
horizon_days - 1; they must lie within the configured quarters.

Target: fails_within_<h>d (classification, int8), e.g. fails_within_30d: 1 if the drive has a
row with failure = 1 dated within [date, date + h - 1] (the failure day itself counts). A drive
that leaves the data without a failure row counts as not failed.
Label censoring: rows whose label window runs past the last available date are dropped,
whatever their label. Keeping the ones with an observed failure would keep only positives there
(selection on the outcome) and inflate the positive rate and PR-AUC.

Features (numeric ones float32):
    model, manufacturer, datacenter  categorical int32 codes over the sorted labels of the train
                     pool (categories.json); -1 = missing or unseen. manufacturer: the first
                     MANUFACTURERS entry with a prefix of the upper-cased model, else "other".
                     datacenter only if the files have that column.
    capacity_tb      capacity_bytes / 1e12 (NaN unless positive)
    age_days         smart_9_raw (power-on hours) / 24
    smart_<id>_raw   for each of smart_attributes
    smart_<id>_delta_<k>d  value(date) - value(date - k) of the same serial, taken from the row
                     exactly k days earlier (NaN if that row is missing): past rows only.
SMART features (raw and delta) that are non-null in fewer than min_coverage of the train-pool
rows are dropped; the notes list them with the coverage of every SMART feature.

Split: u(serial) = int(md5(f"{SPLIT_SALT}:{serial}") first 15 hex digits, 16) / 16**15, the
same on every machine and run; serials with u < test_serial_fraction are test-only, the rest
train-only. Train pool: rows of train serials in train_window. Test: rows of test serials in
test_window, all positives plus the test_negatives negatives with the smallest
md5(f"{sample_seed}:{serial}:{date}") (a uniform sample); TEST_WEIGHT = 1 for positives and
#negatives / #sampled negatives for negatives. Repeated (serial_number, date) rows are reduced
to one (a failure row first, then file order).
Both files are ordered by (date, serial_number); ROW_ID counts the train pool from 0 and
continues in the test set. `date` is stored as a timestamp at midnight, which pandas loads as
datetime64 instead of Python objects.
time_col = "date"; group_col = "serial_number"; cluster_col = "serial_number".
Leakage checks (DatasetMeta.leakage_checks; LeakageError if one fails): no serial in both train
pool and test; train_window.end + horizon_days < test_window.start (in the config and in the
written data); `failure` and label-derived columns are not features; deltas use only rows dated
before the row they describe.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from ..schema import (
    CATEGORIES_FILE,
    META_FILE,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)
from .common import LeakageError, extract, verify_or_record
from .common import download as fetch

PREP_VERSION = 1  # bump when prepare writes different data for the same params
ARCHIVE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q{q}_{year}.zip"
SPLIT_SALT = "advent-backblaze-split"
TIME_COL = "date"
GROUP_COL = "serial_number"
REQUIRED_COLUMNS = ("date", "serial_number", "model", "capacity_bytes", "failure")
# (manufacturer, model prefixes); the first entry with a matching prefix wins.
MANUFACTURERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Seagate", ("SEAGATE", "ST")),
    ("HGST", ("HGST", "HITACHI")),
    ("Toshiba", ("TOSHIBA",)),
    ("Western Digital", ("WDC", "WD", "WUH")),
    ("Crucial", ("CT",)),
    ("Micron", ("MICRON", "MTFD")),
    ("Samsung", ("SAMSUNG",)),
    ("Intel", ("INTEL", "SSDSC")),
    ("Dell", ("DELL",)),
)
EXTRACT_THREADS = 8
_QUARTER = re.compile(r"(\d{4})Q([1-4])")
_DAY_CSV = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv")


@dataclass(frozen=True)
class Params:
    """The validated `dataset` section of a Backblaze config."""

    quarters: tuple[str, ...]
    train_window: tuple[date, date]
    test_window: tuple[date, date]
    horizon_days: int
    test_serial_fraction: float
    test_negatives: int
    smart_attributes: tuple[int, ...]
    delta_days: int
    delta_attributes: tuple[int, ...]
    min_coverage: float
    sample_seed: int

    @classmethod
    def parse(cls, params: dict[str, Any]) -> Params:
        try:
            p = cls(
                quarters=tuple(str(q) for q in params["quarters"]),
                train_window=_window(params["train_window"]),
                test_window=_window(params["test_window"]),
                horizon_days=int(params["horizon_days"]),
                test_serial_fraction=float(params["test_serial_fraction"]),
                test_negatives=int(params["test_negatives"]),
                smart_attributes=tuple(int(i) for i in params["smart_attributes"]),
                delta_days=int(params["smart_deltas"]["days"]),
                delta_attributes=tuple(int(i) for i in params["smart_deltas"]["attributes"]),
                min_coverage=float(params["min_coverage"]),
                sample_seed=int(params["sample_seed"]),
            )
        except KeyError as err:
            raise ValueError(f"backblaze config: missing key {err}") from err
        p._validate()
        return p

    @property
    def target(self) -> str:
        return f"fails_within_{self.horizon_days}d"

    @property
    def first_day(self) -> date:
        """First day read: the deltas of the first train day look back delta_days."""
        return self.train_window[0] - timedelta(days=self.delta_days)

    @property
    def last_day(self) -> date:
        """Last day read: the label window of the last test day ends here."""
        return self.test_window[1] + timedelta(days=self.horizon_days - 1)

    def _validate(self) -> None:
        problems = []
        if not self.quarters or not all(_QUARTER.fullmatch(q) for q in self.quarters):
            problems.append(f"quarters must look like '2026Q3', got {list(self.quarters)}")
        if self.train_window[0] > self.train_window[1] or self.test_window[0] > self.test_window[1]:
            problems.append("a window starts after it ends")
        if self.horizon_days < 1 or self.delta_days < 1:
            problems.append("horizon_days and smart_deltas.days must be >= 1")
        if not 0 < self.test_serial_fraction < 1:
            problems.append("test_serial_fraction must lie in (0, 1)")
        if self.test_negatives < 1:
            problems.append("test_negatives must be >= 1")
        if not 0 <= self.min_coverage <= 1:
            problems.append("min_coverage must lie in [0, 1]")
        if len(set(self.smart_attributes)) < len(self.smart_attributes) or len(
            set(self.delta_attributes)
        ) < len(self.delta_attributes):
            problems.append("SMART attribute lists must not repeat an attribute")
        missing = [
            q for q in _quarters_between(self.first_day, self.last_day) if q not in self.quarters
        ]
        if missing:
            problems.append(f"days {self.first_day}..{self.last_day} are read: add {missing}")
        if problems:
            raise ValueError("backblaze config: " + "; ".join(problems))


def archive_name(quarter: str) -> str:
    """'2026Q3' -> 'data_Q3_2026.zip'."""
    year, q = _quarter_parts(quarter)
    return f"data_Q{q}_{year}.zip"


def archive_url(quarter: str) -> str:
    year, q = _quarter_parts(quarter)
    return ARCHIVE_URL.format(q=q, year=year)


def download(params: dict[str, Any], raw_dir: Path) -> list[Path]:
    """Fetch the configured quarterly archives into raw_dir; existing files are only verified."""
    quarters = Params.parse(params).quarters
    return [fetch(archive_url(q), Path(raw_dir) / archive_name(q)) for q in quarters]


def prepare(params: dict[str, Any], raw_dir: Path, out_dir: Path, name: str) -> DatasetMeta:
    """Build train_pool.parquet, test.parquet, categories.json and meta.json in out_dir."""
    p = Params.parse(params)
    _check_time_gap(p.train_window[1], p.test_window[0], p.horizon_days)
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META_FILE).unlink(missing_ok=True)  # an interrupted run must not look prepared
    archives = [raw_dir / archive_name(q) for q in p.quarters]
    absent = [a.name for a in archives if not a.exists()]
    if absent:
        raise FileNotFoundError(f"Missing {absent} in {raw_dir}; download them first")
    sources = [
        {
            "url": archive_url(q),
            "path": f"{raw_dir.name}/{a.name}",
            "sha256": verify_or_record(a),
            "bytes": a.stat().st_size,
        }
        for q, a in zip(p.quarters, archives, strict=True)
    ]
    with tempfile.TemporaryDirectory(prefix=".work-", dir=out_dir) as tmp:
        work = Path(tmp)
        start = time.perf_counter()
        days = _extract_days(archives, work / "csv", p.first_day, p.last_day)
        _log(f"extracted {len(days)} daily CSVs", start)
        with duckdb.connect(str(work / "work.duckdb")) as con:
            con.execute("SET enable_progress_bar = false")
            fields = _build(con, p, days, out_dir)
    meta = DatasetMeta(
        name=name,
        source="backblaze",
        params=params,
        prep_version=PREP_VERSION,
        source_files=sources,
        **fields,
    )
    meta.save(out_dir / META_FILE)
    _log(f"{name}: {meta.train_pool_rows:,} pool rows, {meta.test_rows:,} test rows")
    return meta


# ---------------------------------------------------------------------------------------------
# Pipeline steps (DuckDB tables: days -> failures, rows -> cat_<column>, test_neg)
# ---------------------------------------------------------------------------------------------
def _build(
    con: duckdb.DuckDBPyConnection, p: Params, days: dict[date, Path], out_dir: Path
) -> dict[str, Any]:
    """Write the parquet files and categories.json; returns the remaining DatasetMeta fields."""
    if not days:
        raise ValueError(f"No daily CSVs for {p.first_day}..{p.last_day} in the archives")
    span = (p.last_day - p.first_day).days + 1
    missing_days = [
        str(d) for d in (p.first_day + timedelta(days=i) for i in range(span)) if d not in days
    ]
    last_day = max(days)

    start = time.perf_counter()
    has_datacenter, absent_columns = _load_days(con, list(days.values()), p)
    duplicates = _drop_duplicates(con)
    _log("loaded the daily rows", start)

    start = time.perf_counter()
    smart_features = _label_and_featurize(con, p, has_datacenter)
    censored = _censor(con, p.horizon_days, last_day)
    coverage = _coverage(con, smart_features)
    kept = [c for c in smart_features if coverage[c] >= p.min_coverage]
    categorical = ["model", "manufacturer"] + (["datacenter"] if has_datacenter else [])
    categories = {c: _encode(con, c) for c in categorical}
    features = [*categorical, "capacity_tb", "age_days", *kept]
    n_negatives, n_sampled = _sample_test_negatives(con, p.test_negatives, p.sample_seed)
    weight = n_negatives / n_sampled if n_sampled else 1.0
    _log("labels, features and test sample", start)

    start = time.perf_counter()
    pool_path, test_path = out_dir / TRAIN_POOL_FILE, out_dir / TEST_FILE
    n_pool = _write_split(con, pool_path, "NOT r.is_test", features, categorical, p.target, 0)
    in_test = (
        "r.is_test AND (r.label OR EXISTS (SELECT 1 FROM test_neg t "
        "WHERE t.serial_number = r.serial_number AND t.date = r.date))"
    )
    n_test = _write_split(con, test_path, in_test, features, categorical, p.target, n_pool, weight)
    if n_test == 0:
        raise ValueError("The test set is empty: check test_window and quarters")
    (out_dir / CATEGORIES_FILE).write_text(json.dumps(categories, indent=2) + "\n")
    _log("wrote the prepared files", start)

    past_violations = _row(con, "SELECT count(*) FROM rows WHERE past_date >= date")[0]
    checks = check_leakage(con, pool_path, test_path, features, p, past_violations)
    stats = _summary(con, p, pool_path, test_path)
    notes = [
        f"Daily CSVs {min(days)}..{last_day}: {len(days)} files; missing days: {missing_days}",
        *stats["notes"],
        f"Test negatives: {n_sampled:,} sampled uniformly of {n_negatives:,} "
        f"(TEST_WEIGHT {weight:.6g})",
        f"Censored rows dropped (label window past {last_day}, whatever the label): "
        f"train pool {censored[0]:,}, test {censored[1]:,}",
        f"Repeated (serial_number, date) rows removed: {duplicates}",
        f"SMART columns absent from all files (all NULL): {absent_columns}",
        f"SMART features dropped (non-null in < {p.min_coverage:g} of train-pool rows): "
        f"{[c for c in smart_features if c not in kept]}",
        "Non-null share in the train pool: "
        + ", ".join(f"{c} {share:.3f}" for c, share in coverage.items()),
        "Categories in the train pool: "
        + ", ".join(f"{c} {len(labels)}" for c, labels in categories.items()),
        "manufacturer = first match of the upper-cased model prefix: "
        + "; ".join(f"{m} {'/'.join(prefixes)}" for m, prefixes in MANUFACTURERS)
        + "; otherwise other",
    ]
    return {
        "features": features,
        "categorical": categorical,
        "targets": {p.target: "classification"},
        "time_col": TIME_COL,
        "group_col": GROUP_COL,
        "cluster_col": GROUP_COL,
        "train_pool_rows": n_pool,
        "test_rows": n_test,
        "train_period": stats["train_period"],
        "test_period": stats["test_period"],
        "positive_rate": {p.target: stats["positive_rate"]},
        "leakage_checks": checks,
        "notes": notes,
    }


def _extract_days(archives: list[Path], dest: Path, first: date, last: date) -> dict[date, Path]:
    """Extract the daily CSVs dated first..last from the archives; returns {day: csv path}."""
    jobs = []
    for archive in archives:
        with zipfile.ZipFile(archive) as handle:
            for member in handle.namelist():
                day = _member_day(member)
                if day is not None and first <= day <= last:
                    jobs.append((day, archive, member))

    def run(job: tuple[date, Path, str]) -> tuple[date, Path]:
        day, archive, member = job
        return day, extract(archive, dest / archive.stem, [member])[0]

    with ThreadPoolExecutor(max_workers=EXTRACT_THREADS) as pool:
        return dict(sorted(pool.map(run, jobs)))


def _member_day(member: str) -> date | None:
    """The date of a daily CSV member such as 'data_Q2_2026/2026-05-20.csv', else None."""
    if member.startswith("__MACOSX/"):
        return None
    match = _DAY_CSV.fullmatch(member.rsplit("/", 1)[-1])
    return date.fromisoformat(match.group(1)) if match else None


def _load_days(
    con: duckdb.DuckDBPyConnection, csvs: list[Path], p: Params
) -> tuple[bool, list[str]]:
    """Table `days`: the projected rows of both windows (plus the delta lookback) and every
    failure row, with the serial's split.

    Returns (the files have a datacenter column, configured SMART columns absent from all files).
    """
    files = "[" + ", ".join(_quote(str(path)) for path in csvs) + "]"
    options = "union_by_name = true, header = true"
    described = con.execute(f"DESCRIBE SELECT * FROM read_csv({files}, {options})").fetchall()
    available = {row[0] for row in described}
    missing = [c for c in REQUIRED_COLUMNS if c not in available]
    if missing:
        raise ValueError(f"The Backblaze CSVs lack the required columns {missing}")
    types = {
        "date": "DATE",
        "serial_number": "VARCHAR",
        "model": "VARCHAR",
        "capacity_bytes": "DOUBLE",
        "failure": "INTEGER",
    }
    select = [
        "date",
        "trim(serial_number) AS serial_number",
        "nullif(trim(model), '') AS model",
        "capacity_bytes",
        "failure",
    ]
    has_datacenter = "datacenter" in available
    if has_datacenter:
        types["datacenter"] = "VARCHAR"
        select.append("nullif(trim(datacenter), '') AS datacenter")
    absent = []
    for column in _smart_columns(p):
        if column in available:
            types[column] = "DOUBLE"
            select.append(column)
        else:
            absent.append(column)
            select.append(f"CAST(NULL AS DOUBLE) AS {column}")
    types_sql = "{" + ", ".join(f"{_quote(k)}: {_quote(v)}" for k, v in types.items()) + "}"
    unit = _unit_hash(f"'{SPLIT_SALT}:' || serial_number")
    (train_start, train_end), (test_start, test_end) = p.train_window, p.test_window
    lookback = timedelta(days=p.delta_days)
    con.execute(f"""
        CREATE TABLE days AS
        WITH src AS (
            SELECT {", ".join(select)}
            FROM read_csv({files}, {options}, types = {types_sql})
        ), split AS (
            SELECT *, {unit} < {p.test_serial_fraction!r} AS is_test
            FROM src
            WHERE serial_number <> '' AND date IS NOT NULL
        )
        SELECT * FROM split
        WHERE failure = 1
           OR (NOT is_test AND date BETWEEN {_day(train_start - lookback)} AND {_day(train_end)})
           OR (is_test AND date BETWEEN {_day(test_start - lookback)} AND {_day(test_end)})
    """)
    return has_datacenter, absent


def _drop_duplicates(con: duckdb.DuckDBPyConnection) -> int:
    """Keep one row per (serial_number, date): a failure row first, then the first in file order.

    Returns the number of rows removed.
    """
    extra = _row(
        con,
        """SELECT coalesce(sum(n - 1), 0) FROM (
               SELECT count(*) AS n FROM days GROUP BY serial_number, date HAVING n > 1)""",
    )[0]
    if extra:
        con.execute("""
            DELETE FROM days WHERE rowid IN (
                SELECT rowid FROM (
                    SELECT rowid, row_number() OVER (
                        PARTITION BY serial_number, date ORDER BY failure DESC, rowid) AS n_row
                    FROM days)
                WHERE n_row > 1)
        """)
    return int(extra)


def _label_and_featurize(
    con: duckdb.DuckDBPyConnection, p: Params, has_datacenter: bool
) -> list[str]:
    """Table `rows`: the window rows with split, label, features and the date of the row their
    deltas refer to (`past_date`). Returns the SMART feature columns: raw values, then deltas.
    """
    k, h = p.delta_days, p.horizon_days
    raw = [f"smart_{i}_raw" for i in p.smart_attributes]
    deltas = {i: f"smart_{i}_delta_{k}d" for i in p.delta_attributes}
    columns = [
        "d.date",
        "d.serial_number",
        "d.is_test",
        "d.model",
        f"{_manufacturer('d.model')} AS manufacturer",
        *(["d.datacenter"] if has_datacenter else []),
        "CAST(CASE WHEN d.capacity_bytes > 0 THEN d.capacity_bytes / 1e12 END AS FLOAT)"
        " AS capacity_tb",
        "CAST(d.smart_9_raw / 24 AS FLOAT) AS age_days",
        *(f"CAST(d.{c} AS FLOAT) AS {c}" for c in raw),
        *(f"CAST(d.smart_{i}_raw - past.smart_{i}_raw AS FLOAT) AS {c}" for i, c in deltas.items()),
        "past.date AS past_date",
    ]
    (train_start, train_end), (test_start, test_end) = p.train_window, p.test_window
    con.execute(
        "CREATE TABLE failures AS SELECT DISTINCT serial_number, date FROM days WHERE failure = 1"
    )
    con.execute(f"""
        CREATE TABLE rows AS
        SELECT {", ".join(columns)},
            EXISTS (
                SELECT 1 FROM failures f
                WHERE f.serial_number = d.serial_number
                  AND f.date BETWEEN d.date AND d.date + {h - 1}
            ) AS label
        FROM days d
        LEFT JOIN days past
            ON past.serial_number = d.serial_number AND past.date = d.date - {k}
        WHERE (NOT d.is_test AND d.date BETWEEN {_day(train_start)} AND {_day(train_end)})
           OR (d.is_test AND d.date BETWEEN {_day(test_start)} AND {_day(test_end)})
    """)
    return raw + list(deltas.values())


def _censor(con: duckdb.DuckDBPyConnection, horizon_days: int, last_day: date) -> tuple[int, int]:
    """Drop rows whose label window ends after last_day, positive or not.

    Returns the dropped (train pool, test) row counts.
    """
    condition = f"date + {horizon_days - 1} > {_day(last_day)}"
    counts = _row(
        con,
        "SELECT count(*) FILTER (WHERE NOT is_test), count(*) FILTER (WHERE is_test) "
        f"FROM rows WHERE {condition}",
    )
    con.execute(f"DELETE FROM rows WHERE {condition}")
    return int(counts[0]), int(counts[1])


def _coverage(con: duckdb.DuckDBPyConnection, columns: list[str]) -> dict[str, float]:
    """Non-null share of each column among the train-pool rows."""
    counts = ", ".join(["count(*)", *(f"count({c})" for c in columns)])
    row = _row(con, f"SELECT {counts} FROM rows WHERE NOT is_test")
    if row[0] == 0:
        raise ValueError("The train pool is empty: check train_window and quarters")
    return {c: n / row[0] for c, n in zip(columns, row[1:], strict=True)}


def _encode(con: duckdb.DuckDBPyConnection, column: str) -> list[str]:
    """Table cat_<column> (label -> code) over the sorted train-pool labels; returns the labels."""
    con.execute(f"""
        CREATE TABLE cat_{column} AS
        SELECT label, CAST(row_number() OVER (ORDER BY label) - 1 AS INTEGER) AS code
        FROM (SELECT DISTINCT {column} AS label FROM rows
              WHERE NOT is_test AND {column} IS NOT NULL)
    """)
    labels = con.execute(f"SELECT label FROM cat_{column} ORDER BY code").fetchall()
    return [row[0] for row in labels]


def _sample_test_negatives(
    con: duckdb.DuckDBPyConnection, n_wanted: int, seed: int
) -> tuple[int, int]:
    """Table test_neg (serial_number, date): a uniform sample of the negative test rows.

    Returns (negatives available, negatives sampled).
    """
    n_negatives = int(_row(con, "SELECT count(*) FROM rows WHERE is_test AND NOT label")[0])
    n_sampled = min(n_wanted, n_negatives)
    con.execute(f"""
        CREATE TABLE test_neg AS
        SELECT serial_number, date FROM rows WHERE is_test AND NOT label
        ORDER BY md5('{seed}:' || serial_number || ':' || CAST(date AS VARCHAR)),
                 date, serial_number
        LIMIT {n_sampled}
    """)
    return n_negatives, n_sampled


def _write_split(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    where: str,
    features: list[str],
    categorical: list[str],
    target: str,
    first_row_id: int,
    negative_weight: float | None = None,
) -> int:
    """Write the selected rows ordered by (date, serial_number) to parquet; returns the count.

    With negative_weight, a TEST_WEIGHT column is added (1 for positives).
    """
    columns = [
        f"CAST(row_number() OVER (ORDER BY r.date, r.serial_number) - 1 + {first_row_id}"
        f" AS BIGINT) AS {ROW_ID}",
        f"CAST(r.date AS TIMESTAMP) AS {TIME_COL}",
        f"r.serial_number AS {GROUP_COL}",
        *(
            f"CAST(coalesce(cat_{c}.code, -1) AS INTEGER) AS {c}" if c in categorical else f"r.{c}"
            for c in features
        ),
        f"CAST(r.label AS TINYINT) AS {target}",
    ]
    if negative_weight is not None:
        columns.append(
            f"CAST(CASE WHEN r.label THEN 1 ELSE {negative_weight!r} END AS FLOAT) AS {TEST_WEIGHT}"
        )
    joins = " ".join(f"LEFT JOIN cat_{c} ON cat_{c}.label = r.{c}" for c in categorical)
    con.execute(f"""
        COPY (
            SELECT {", ".join(columns)} FROM rows r {joins}
            WHERE {where}
            ORDER BY r.date, r.serial_number
        ) TO {_quote(str(path))} (FORMAT parquet, COMPRESSION zstd)
    """)
    return int(_row(con, f"SELECT count(*) FROM read_parquet({_quote(str(path))})")[0])


def check_leakage(
    con: duckdb.DuckDBPyConnection,
    pool_path: Path,
    test_path: Path,
    features: list[str],
    p: Params,
    past_violations: int,
) -> dict[str, Any]:
    """Run the leakage checks on the written files; raises LeakageError if one fails.

    past_violations: rows whose delta reference row is not dated before the row itself.
    """
    pool, test = _quote(str(pool_path)), _quote(str(test_path))
    shared = _row(
        con,
        f"""SELECT count(*) FROM (SELECT DISTINCT {GROUP_COL} FROM read_parquet({pool}))
            JOIN (SELECT DISTINCT {GROUP_COL} FROM read_parquet({test})) USING ({GROUP_COL})""",
    )[0]
    train_last = _row(con, f"SELECT max({TIME_COL})::DATE FROM read_parquet({pool})")[0]
    test_first = _row(con, f"SELECT min({TIME_COL})::DATE FROM read_parquet({test})")[0]
    forbidden = {"failure", "label", "past_date", "is_test", p.target}
    checks = {
        "serials_disjoint": {"passed": shared == 0, "shared_serials": int(shared)},
        "time_gap": {
            "passed": train_last + timedelta(days=p.horizon_days) < test_first,
            "train_last": str(train_last),
            "test_first": str(test_first),
            "horizon_days": p.horizon_days,
        },
        "no_label_features": {
            "passed": not forbidden & set(features),
            "forbidden": sorted(forbidden),
        },
        "deltas_past_only": {
            "passed": p.delta_days >= 1 and past_violations == 0,
            "lag_days": p.delta_days,
            "rows_with_non_past_reference": int(past_violations),
        },
    }
    failed = [check for check, result in checks.items() if not result["passed"]]
    if failed:
        raise LeakageError(f"Leakage checks failed: {failed}: {checks}")
    return checks


def _check_time_gap(train_end: date, test_start: date, horizon_days: int) -> None:
    if not train_end + timedelta(days=horizon_days) < test_start:
        raise LeakageError(
            f"train_window.end + horizon_days must be before test_window.start, otherwise train "
            f"labels see failures inside the test window ({train_end} + {horizon_days} days >= "
            f"{test_start})"
        )


def _summary(
    con: duckdb.DuckDBPyConnection, p: Params, pool_path: Path, test_path: Path
) -> dict[str, Any]:
    """Periods, positive rates and descriptive notes, from the written files."""
    pool, test = _quote(str(pool_path)), _quote(str(test_path))
    y, w = p.target, TEST_WEIGHT
    drives = f"count(DISTINCT {GROUP_COL}), count(DISTINCT {GROUP_COL}) FILTER (WHERE {y} = 1)"
    period = f"min({TIME_COL})::DATE, max({TIME_COL})::DATE"
    pool_stats = _row(
        con, f"SELECT {period}, avg({y}), sum({y}), {drives} FROM read_parquet({pool})"
    )
    test_stats = _row(
        con,
        f"SELECT {period}, sum({y} * {w}) / sum({w}), sum({y}), {drives} FROM read_parquet({test})",
    )
    (train_start, train_end), (test_start, test_end) = p.train_window, p.test_window
    reach = timedelta(days=p.horizon_days - 1)
    train_span = f"{_day(train_start)} AND {_day(train_end + reach)}"
    test_span = f"{_day(test_start)} AND {_day(test_end + reach)}"
    failures = _row(
        con,
        f"""SELECT count(*) FILTER (WHERE NOT is_test AND date BETWEEN {train_span}),
                   count(*) FILTER (WHERE is_test AND date BETWEEN {test_span})
            FROM days WHERE failure = 1""",
    )
    notes = [
        f"Drives: train pool {pool_stats[4]:,}, test {test_stats[4]:,}",
        f"Failures that can label window rows: train serials {failures[0]:,} "
        f"({train_start}..{train_end + reach}), test serials {failures[1]:,} "
        f"({test_start}..{test_end + reach})",
        f"Positive rows ({y}): train pool {int(pool_stats[3]):,} from {pool_stats[5]:,} drives, "
        f"test {int(test_stats[3]):,} from {test_stats[5]:,} drives (all kept)",
    ]
    return {
        "train_period": [str(pool_stats[0]), str(pool_stats[1])],
        "test_period": [str(test_stats[0]), str(test_stats[1])],
        "positive_rate": {
            "train_pool": float(pool_stats[2]),
            "test_weighted": float(test_stats[2]),
        },
        "notes": notes,
    }


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def _window(window: dict[str, Any]) -> tuple[date, date]:
    return date.fromisoformat(str(window["start"])), date.fromisoformat(str(window["end"]))


def _quarter_parts(quarter: str) -> tuple[str, str]:
    """'2026Q3' -> ('2026', '3')."""
    match = _QUARTER.fullmatch(quarter)
    if match is None:
        raise ValueError(f"Quarters look like '2026Q3', got {quarter!r}")
    return match.group(1), match.group(2)


def _quarters_between(first: date, last: date) -> list[str]:
    """Every quarter with a day in first..last, e.g. ['2026Q2', '2026Q3']."""
    quarters = []
    year, q = first.year, (first.month - 1) // 3 + 1
    while (year, q) <= (last.year, (last.month - 1) // 3 + 1):
        quarters.append(f"{year}Q{q}")
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)
    return quarters


def _smart_columns(p: Params) -> list[str]:
    """Raw SMART columns to read: features, delta sources and smart_9 (age)."""
    ids = sorted({9, *p.smart_attributes, *p.delta_attributes})
    return [f"smart_{i}_raw" for i in ids]


def _unit_hash(key_sql: str) -> str:
    """SQL for a number in [0, 1): the first 15 hex digits of md5(key) / 16**15."""
    return f"(CAST('0x' || substr(md5({key_sql}), 1, 15) AS BIGINT) / {16**15}.0)"


def _manufacturer(model_sql: str) -> str:
    """SQL CASE mapping a model string to its manufacturer (MANUFACTURERS)."""
    upper = f"upper({model_sql})"
    whens = " ".join(
        "WHEN "
        + " OR ".join(f"starts_with({upper}, {_quote(prefix)})" for prefix in prefixes)
        + f" THEN {_quote(manufacturer)}"
        for manufacturer, prefixes in MANUFACTURERS
    )
    return f"CASE WHEN {model_sql} IS NULL THEN NULL {whens} ELSE 'other' END"


def _row(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[Any, ...]:
    """The first row of a query (fetching all of it, as DuckDB 2 requires before the next one)."""
    return con.execute(sql).fetchall()[0]


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _day(day: date) -> str:
    return f"DATE '{day.isoformat()}'"


def _log(message: str, since: float | None = None) -> None:
    elapsed = f" ({time.perf_counter() - since:.1f}s)" if since is not None else ""
    print(f"[backblaze] {message}{elapsed}", flush=True)
