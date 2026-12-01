"""Tests for the BTS flight source on tiny synthetic monthly archives (offline unless marked)."""

from __future__ import annotations

import calendar
import json
import random
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import requests

from advent.data import bts, common
from advent.schema import (
    CATEGORIES_FILE,
    META_FILE,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)

# BTS layout: the columns the reader needs plus post-departure columns it must ignore.
HEADER = [
    "Year",
    "Month",
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "OriginState",
    "Dest",
    "DestState",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "TaxiOut",
    "WheelsOff",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
    "CarrierDelay",
]
STATES = {"ATL": "GA", "LAX": "CA", "ORD": "IL", "DEN": "CO", "XYZ": "TT"}
DAILY = [  # carrier, flight number, origin, dest, scheduled departure, scheduled arrival
    ("AA", 100, "ATL", "LAX", "0805", "1010"),
    ("DL", 200, "ATL", "ORD", "0840", "0950"),
    ("AA", 101, "LAX", "ATL", "1300", "2050"),
    ("UA", 300, "ORD", "DEN", "1500", "1645"),
]
EXTRA = {  # (year, month) -> flights on single days
    (2025, 10): [
        (date(2025, 10, 15), "UA", 301, "ORD", "DEN", "1530", "1715", {"diverted": True}),
        (date(2025, 10, 20), "DL", 777, "DEN", "LAX", "1200", "1330", {}),
    ],
    (2025, 11): [
        (date(2025, 11, 26), "AA", 102, "ATL", "LAX", "0830", "1035", {"cancelled": True})
    ],
    (2025, 12): [
        (date(2025, 12, 24), "DL", 900, "ATL", "XYZ", "0900", "1100", {}),
        (date(2025, 12, 26), "ZZ", 1, "ORD", "DEN", "1505", "1650", {}),
    ],
}
FORBIDDEN_OUTPUT = {"DepTime", "DepDelay", "TaxiOut", "WheelsOff", "ArrTime", "Tail_Number"}


def flight(day, carrier, number, origin, dest, dep, arr, cancelled=False, diverted=False) -> dict:
    """One row with BTS conventions: hhmm strings, 0.00/1.00 flags, empty = missing."""
    flown = not cancelled
    arrived = flown and not diverted
    return {
        "Year": day.year,
        "Month": day.month,
        "FlightDate": day,
        "Reporting_Airline": carrier,
        "Tail_Number": f"N{number}" if flown else "",
        "Flight_Number_Reporting_Airline": str(number),
        "Origin": origin,
        "OriginState": STATES[origin],
        "Dest": dest,
        "DestState": STATES[dest],
        "CRSDepTime": dep,
        "DepTime": dep if flown else None,
        "DepDelay": 3.0 if flown else None,
        "TaxiOut": 12.0 if flown else None,
        "WheelsOff": dep if flown else None,
        "CRSArrTime": arr,
        "ArrTime": arr if arrived else None,
        "ArrDelay": float((day.day * 7 + number) % 50 - 10) if arrived else None,
        "Cancelled": float(cancelled),
        "CancellationCode": "" if flown else "B",
        "Diverted": float(diverted),
        "CRSElapsedTime": 125.0,
        "ActualElapsedTime": 120.0 if arrived else None,
        "AirTime": 100.0 if arrived else None,
        "Distance": 600.0 + number,
        "CarrierDelay": None,
    }


def month_rows(year: int, month: int) -> list[dict]:
    days = [date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    rows = [flight(day, *spec) for day in days for spec in DAILY]
    rows += [flight(*spec, **flags) for *spec, flags in EXTRA.get((year, month), [])]
    return rows


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)  # int, date (ISO)


def write_archives(raw_dir: Path, shuffle_seed: int | None = None) -> dict[tuple[int, int], list]:
    """Write Oct-Dec 2025 as BTS archives (CSV with a trailing comma per line, plus a readme)."""
    data = {(2025, m): month_rows(2025, m) for m in (10, 11, 12)}
    for (year, month), rows in data.items():
        rows = list(rows)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(rows)
        lines = [",".join(f'"{c}"' for c in HEADER) + ","]
        lines += [",".join(_cell(row[c]) for c in HEADER) + "," for row in rows]
        path = bts.archive_path(raw_dir, year, month)
        path.parent.mkdir(parents=True, exist_ok=True)
        csv_name = (
            f"On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_{year}_{month}.csv"
        )
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(csv_name, "\n".join(lines) + "\n")
            archive.writestr("readme.html", "<html></html>")
    return data


def params(**overrides) -> dict:
    base = {
        "source": "bts",
        "train_months": {"start": "2025-10", "end": "2025-11"},
        "test_months": {"start": "2025-12", "end": "2025-12"},
        "test_rows": None,
        "max_train_pool_rows": None,
        "sample_seed": 0,
    }
    return base | overrides


def run_prepare(raw_dir: Path, out_dir: Path, **overrides):
    meta = bts.prepare(params(**overrides), raw_dir, out_dir, out_dir.name)
    pool = pd.read_parquet(out_dir / TRAIN_POOL_FILE)
    test = pd.read_parquet(out_dir / TEST_FILE)
    categories = json.loads((out_dir / CATEGORIES_FILE).read_text())
    return pool, test, meta, categories


def with_labels(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    out = df.copy()
    for col, labels in categories.items():
        out[f"{col}_label"] = [labels[code] if code >= 0 else None for code in df[col]]
    return out


@pytest.fixture(autouse=True)
def checksums_in_tmp(tmp_path, monkeypatch):
    """Keep recorded checksums out of the repository's configs/checksums."""
    monkeypatch.setattr(common, "CHECKSUMS_DIR", tmp_path / "checksums")


@pytest.fixture
def prepared(tmp_path):
    data = write_archives(tmp_path / "raw")
    return (*run_prepare(tmp_path / "raw", tmp_path / "flights_test"), data)


def test_months_and_archive_names():
    assert bts.months({"start": "2024-11", "end": "2025-02"}) == [
        (2024, 11),
        (2024, 12),
        (2025, 1),
        (2025, 2),
    ]
    with pytest.raises(ValueError):
        bts.months({"start": "2025-02", "end": "2025-01"})
    url = bts.archive_url(2025, 1)
    assert url.endswith("On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_1.zip")
    assert bts.archive_path(Path("raw"), 2025, 1) == Path("raw") / url.rsplit("/", 1)[1]


def test_days_to_nearest_holiday_is_signed():
    dates = np.array(
        [
            "2025-10-13",  # Columbus Day
            "2025-11-19",  # 8 days after Veterans Day and 8 before Thanksgiving: the upcoming one
            "2025-11-26",  # day before Thanksgiving
            "2025-11-28",  # day after Thanksgiving
            "2025-12-29",  # New Year's Day (3 days) is nearer than Christmas (4 days)
            "2026-07-03",  # July 4th 2026 is a Saturday, observed on Friday
        ],
        dtype="datetime64[D]",
    )
    result = bts.days_to_nearest_holiday(dates)
    assert result.dtype == np.int16
    assert result.tolist() == [0, -8, -1, 1, -3, 0]


def test_uniform_sample_is_deterministic_and_independent_per_stream():
    assert bts.uniform_sample(5, None, 0, 0).tolist() == [0, 1, 2, 3, 4]
    assert bts.uniform_sample(5, 9, 0, 0).tolist() == [0, 1, 2, 3, 4]
    sample = bts.uniform_sample(1000, 100, 3, 0)
    assert len(set(sample)) == 100 and sample.min() >= 0 and sample.max() < 1000
    assert np.array_equal(sample, bts.uniform_sample(1000, 100, 3, 0))
    assert not np.array_equal(sample, bts.uniform_sample(1000, 100, 3, 1))


def test_forbidden_references():
    found = bts.forbidden_references(
        {
            "fine": "CRSDepTime // 100 * 60 + CRSArrTime % 100 + CRSElapsedTime",
            "dep_delay": "DepDelay + 1",
            "actual_arrival": "count(*) OVER (PARTITION BY FlightDate, ArrTime)",
            "diverted_to": "Div1Airport",
            "tail": "Tail_Number",
            "cause": "WeatherDelay",
            "target": "cancelled",
        }
    )
    assert found == {
        "dep_delay": ["DepDelay"],
        "actual_arrival": ["ArrTime"],
        "diverted_to": ["Div1Airport"],
        "tail": ["Tail_Number"],
        "cause": ["WeatherDelay"],
        "target": ["cancelled"],
    }
    assert bts.forbidden_references({**bts.NUMERIC_SQL, **bts.CATEGORICAL_SQL}) == {}


def test_prepare_layout_meta_and_dtypes(prepared, tmp_path):
    pool, test, meta, categories, data = prepared
    columns = [ROW_ID, *bts.FEATURES, "arr_delay_min", "cancelled", "flight_date"]
    assert list(pool.columns) == columns
    assert list(test.columns) == [*columns, TEST_WEIGHT]
    assert not FORBIDDEN_OUTPUT & set(test.columns)
    for col in bts.FEATURES:
        expected = np.int32 if col in bts.CATEGORICAL_SQL else np.float32
        assert pool[col].dtype == expected and test[col].dtype == expected, col
    assert pool[ROW_ID].dtype == np.int64 and pool["cancelled"].dtype == np.int8
    assert pool["arr_delay_min"].dtype == np.float32
    assert pd.api.types.is_datetime64_any_dtype(pool["flight_date"])
    assert test[TEST_WEIGHT].dtype == np.float32 and (test[TEST_WEIGHT] == 1.0).all()

    n_train = len(data[2025, 10]) + len(data[2025, 11])
    assert pool[ROW_ID].tolist() == list(range(n_train))
    assert test[ROW_ID].tolist() == list(range(n_train, n_train + len(data[2025, 12])))

    assert meta.features == bts.FEATURES and meta.categorical == list(bts.CATEGORICAL_SQL)
    assert meta.targets == {"arr_delay_min": "regression", "cancelled": "classification"}
    assert (meta.time_col, meta.group_col, meta.cluster_col) == ("flight_date", None, "flight_date")
    assert (meta.train_pool_rows, meta.test_rows) == (len(pool), len(test))
    assert meta.train_period == ["2025-10-01", "2025-11-30"]
    assert meta.test_period == ["2025-12-01", "2025-12-31"]
    assert meta.positive_rate["cancelled"] == {"train_pool": 1 / n_train, "test_weighted": 0.0}
    assert meta.leakage_checks == {
        "features_known_before_departure": True,
        "train_before_test": True,
        "train_only_statistics": True,
    }
    assert meta.params == params()
    assert [f["url"] for f in meta.source_files] == [bts.archive_url(2025, m) for m in (10, 11, 12)]
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in meta.source_files)
    assert DatasetMeta.load(tmp_path / "flights_test" / META_FILE) == meta


def test_targets_calendar_and_schedule_features(prepared):
    pool, test, _, categories, _ = prepared
    pool, test = with_labels(pool, categories), with_labels(test, categories)

    def row(df, day, route, dep_minute):
        hit = df[
            (df.flight_date == pd.Timestamp(day))
            & (df.route_label == route)
            & (df.crs_dep_minute_of_day == dep_minute)
        ]
        assert len(hit) == 1
        return hit.iloc[0]

    cancelled = row(pool, "2025-11-26", "ATL-LAX", 8 * 60 + 30)
    assert cancelled.cancelled == 1 and np.isnan(cancelled.arr_delay_min)
    # ATL, 08:xx on Nov 26: two daily flights plus the cancelled one, which was scheduled too
    assert cancelled.origin_sched_deps_same_hour == 3
    assert cancelled.carrier_origin_sched_deps_same_day == 2  # AA 100 and AA 102
    assert cancelled.days_to_nearest_us_holiday == -1  # Thanksgiving is Nov 27

    diverted = row(pool, "2025-10-15", "ORD-DEN", 15 * 60 + 30)
    assert diverted.cancelled == 0 and np.isnan(diverted.arr_delay_min)
    assert diverted.origin_sched_deps_same_hour == 2

    regular = row(pool, "2025-10-15", "ATL-LAX", 8 * 60 + 5)
    assert regular.arr_delay_min == (15 * 7 + 100) % 50 - 10
    assert regular.origin_sched_deps_same_hour == 2
    assert regular.dest_sched_arrs_same_hour == 1
    assert regular.crs_arr_minute_of_day == 10 * 60 + 10
    assert (regular.crs_elapsed_min, regular.distance_mi) == (125, 700)

    [christmas_eve] = test[test.route == -1].itertuples()  # ATL-XYZ: route unseen in the pool
    assert (christmas_eve.month, christmas_eve.day_of_month) == (12, 24)
    assert christmas_eve.day_of_week == 3  # Wednesday (1 = Monday)
    assert christmas_eve.day_of_year == 358
    assert christmas_eve.days_to_nearest_us_holiday == -1


def test_rows_outside_their_period_are_dropped(tmp_path, monkeypatch):
    stray = (date(2025, 12, 5), "AA", 103, "ATL", "LAX", "0900", "1100", {})  # in the Nov file
    monkeypatch.setitem(EXTRA, (2025, 11), [*EXTRA[2025, 11], stray])
    data = write_archives(tmp_path / "raw")
    pool, test, meta, _ = run_prepare(tmp_path / "raw", tmp_path / "out")
    assert len(pool) == len(data[2025, 10]) + len(data[2025, 11]) - 1
    assert len(test) == len(data[2025, 12])
    assert pool.flight_date.max() == pd.Timestamp("2025-11-30")
    assert meta.notes[0].startswith("1 rows dated outside their period")


def test_categories_and_route_freq_come_from_the_pool_only(prepared):
    pool, test, _, categories, data = prepared
    train_rows = data[2025, 10] + data[2025, 11]
    for col, source in [("carrier", "Reporting_Airline"), ("origin", "Origin"), ("dest", "Dest")]:
        assert categories[col] == sorted({r[source] for r in train_rows})
    assert "XYZ" not in categories["dest"] and "TT" not in categories["dest_state"]
    assert "ZZ" not in categories["carrier"]

    pool, test = with_labels(pool, categories), with_labels(test, categories)
    labels = [f"{r['Origin']}-{r['Dest']}" for r in train_rows]
    route_counts = Counter(labels)
    assert (pool.route_freq == pool.route_label.map(route_counts)).all()
    assert route_counts["DEN-LAX"] == 1

    unseen = test[test.route == -1]
    assert len(unseen) == 1
    assert (unseen.dest.item(), unseen.dest_state.item(), unseen.route_freq.item()) == (-1, -1, 0)
    assert unseen.origin_label.item() == "ATL"  # seen labels keep their code
    seen = test[test.route >= 0]
    assert (seen.route_freq == seen.route_label.map(route_counts)).all()
    assert (test.carrier == -1).sum() == 1  # ZZ flies only in December
    assert (pool[list(categories)] >= 0).all().all()


def test_output_is_deterministic_and_independent_of_file_order(tmp_path, monkeypatch):
    caps = {"max_train_pool_rows": 150, "test_rows": 40, "sample_seed": 7}
    write_archives(tmp_path / "raw_a")
    pool_a, test_a, meta_a, cats_a = run_prepare(tmp_path / "raw_a", tmp_path / "a", **caps)
    assert (len(pool_a), len(test_a)) == (150, 40)
    assert pool_a.flight_date.is_monotonic_increasing  # sorted by the flight key

    other_seed = run_prepare(tmp_path / "raw_a", tmp_path / "c", **(caps | {"sample_seed": 8}))
    assert not other_seed[0].equals(pool_a)
    smaller_pool = run_prepare(
        tmp_path / "raw_a", tmp_path / "d", **(caps | {"max_train_pool_rows": 99})
    )
    assert len(smaller_pool[0]) == 99
    # The pool cap does not change which flights are in the test set (codes may differ).
    same = [*bts.NUMERIC_SQL, "arr_delay_min", "cancelled", "flight_date", TEST_WEIGHT]
    pd.testing.assert_frame_equal(smaller_pool[1][same], test_a[same])

    # Same flights, shuffled inside every CSV: identical output.
    write_archives(tmp_path / "raw_b", shuffle_seed=1)
    monkeypatch.setattr(common, "CHECKSUMS_DIR", tmp_path / "checksums_b")  # other archive bytes
    pool_b, test_b, meta_b, cats_b = run_prepare(tmp_path / "raw_b", tmp_path / "b", **caps)
    pd.testing.assert_frame_equal(pool_a, pool_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert cats_a == cats_b and meta_a.notes == meta_b.notes


def test_feature_with_forbidden_source_fails_before_reading_data(tmp_path, monkeypatch):
    monkeypatch.setitem(bts.NUMERIC_SQL, "dep_delay", "DepDelay")
    with pytest.raises(bts.LeakageError, match="features_known_before_departure"):
        bts.prepare(params(), tmp_path / "no_archives_needed", tmp_path / "out", "out")
    assert not (tmp_path / "out").exists()


def test_failed_data_check_writes_nothing(tmp_path, monkeypatch):
    write_archives(tmp_path / "raw")
    failing = {"train_before_test": False, "train_only_statistics": True}
    monkeypatch.setattr(bts, "data_checks", lambda *args: failing)
    with pytest.raises(bts.LeakageError, match="train_before_test"):
        bts.prepare(params(), tmp_path / "raw", tmp_path / "out", "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == []


def test_data_checks_detect_violations():
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE ok AS SELECT * FROM (VALUES
            (TIMESTAMP '2025-11-01', false, 0, 0, 2.0),
            (TIMESTAMP '2025-11-02', false, 1, 0, 2.0),
            (TIMESTAMP '2025-12-01', true, 0, 0, 2.0),
            (TIMESTAMP '2025-12-02', true, -1, -1, 0.0)
        ) AS t(flight_date, is_test, carrier, route, route_freq)
        """
    )
    categories = {"carrier": ["AA", "DL"], "route": ["ATL-LAX"]}
    passed = {"train_before_test": True, "train_only_statistics": True}
    assert bts.data_checks(con, "ok", categories) == passed

    con.execute("CREATE TABLE late AS SELECT * FROM ok")
    con.execute("UPDATE late SET flight_date = TIMESTAMP '2025-12-05' WHERE carrier = 1")
    assert not bts.data_checks(con, "late", categories)["train_before_test"]

    con.execute("CREATE TABLE counted_test AS SELECT * FROM ok")
    con.execute("UPDATE counted_test SET route_freq = 3.0 WHERE route = 0")  # pool + test rows
    assert not bts.data_checks(con, "counted_test", categories)["train_only_statistics"]

    test_label = {"carrier": ["AA", "DL", "ZZ"], "route": ["ATL-LAX"]}  # ZZ only in the test set
    assert not bts.data_checks(con, "ok", test_label)["train_only_statistics"]


def test_prepare_rejects_test_months_before_train_end(tmp_path):
    overlap = {"train_months": {"start": "2025-10", "end": "2025-12"}}
    with pytest.raises(ValueError, match="test_months"):
        bts.prepare(params(**overlap), tmp_path / "raw", tmp_path / "out", "out")


def test_download_verifies_existing_archives_without_network(tmp_path, monkeypatch):
    write_archives(tmp_path / "raw")

    def no_network(*args, **kwargs):
        raise AssertionError("existing archives must not be downloaded again")

    monkeypatch.setattr(common.requests, "get", no_network)
    paths = bts.download(params(), tmp_path / "raw")
    assert paths == [bts.archive_path(tmp_path / "raw", 2025, m) for m in (10, 11, 12)]
    sums = common.load_checksums("bts")
    assert sorted(sums) == sorted(p.name for p in paths)
    assert bts.download(params(), tmp_path / "raw") == paths  # idempotent, checksums still match


@pytest.mark.network
def test_archive_url_pattern_responds():
    response = requests.head(
        bts.archive_url(2025, 12), headers={"User-Agent": common.USER_AGENT}, timeout=60
    )
    assert response.status_code == 200
    assert int(response.headers["Content-Length"]) > 1_000_000
