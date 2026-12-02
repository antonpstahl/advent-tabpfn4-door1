"""Tests for the BTS flight source on tiny synthetic monthly archives (offline unless marked)."""

from __future__ import annotations

import calendar
import json
import random
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace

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
STATES |= {"BOS": "MA", "HNL": "HI", "GUM": "GU"}  # nowcast tests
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
    return write_rows(raw_dir, data, shuffle_seed=shuffle_seed)


def write_rows(
    raw_dir: Path,
    data: dict[tuple[int, int], list[dict]],
    header: list[str] = HEADER,
    shuffle_seed: int | None = None,
) -> dict[tuple[int, int], list]:
    """Write one BTS archive per (year, month) with the `header` columns of its rows."""
    for (year, month), rows in data.items():
        rows = list(rows)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(rows)
        lines = [",".join(f'"{c}"' for c in header) + ","]
        lines += [",".join(_cell(row[c]) for c in header) + "," for row in rows]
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


def test_categories_come_from_the_pool_only(prepared):
    pool, test, _, categories, data = prepared  # uncapped: the pool is the whole train period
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


def test_route_freq_counts_the_train_period_schedule(tmp_path):
    """Every scheduled train-period flight on the route, cancelled ones included, whatever the
    pool cap; test rows get the same count, 0 on a route without train-period flights."""
    data = write_archives(tmp_path / "raw")
    schedule = Counter(f"{r['Origin']}-{r['Dest']}" for r in data[2025, 10] + data[2025, 11])
    assert schedule["ATL-LAX"] == 61 + 1  # daily, plus the cancelled AA 102
    full = run_prepare(tmp_path / "raw", tmp_path / "full")
    capped = run_prepare(
        tmp_path / "raw", tmp_path / "capped", max_train_pool_rows=40, test_rows=30
    )
    assert len(capped[0]) == 40
    for pool, test, _, categories in (full, capped):
        for df in (with_labels(pool, categories), with_labels(test, categories)):
            seen = df[df.route >= 0]
            assert (seen.route_freq == seen.route_label.map(schedule)).all()
            assert (df[df.route == -1].route_freq == 0).all()  # ATL-XYZ, flown only in December
        atl_lax = with_labels(pool, categories).query("route_label == 'ATL-LAX'")
        assert len(atl_lax) and (atl_lax.route_freq == 62).all()  # not the pool's count
    assert capped[0].route_freq.max() > len(capped[0])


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
            (TIMESTAMP '2025-11-01', false, 0, 0, 'ATL-LAX', 3.0),
            (TIMESTAMP '2025-11-02', false, 1, 0, 'ATL-LAX', 3.0),
            (TIMESTAMP '2025-12-01', true, 0, 0, 'ATL-LAX', 3.0),
            (TIMESTAMP '2025-12-02', true, -1, -1, 'ATL-XYZ', 0.0),
            (TIMESTAMP '2025-12-03', true, 1, -1, 'DEN-LAX', 1.0)
        ) AS t(flight_date, is_test, carrier, route, route_label, route_freq)
        """
    )
    # train-period flights per route: ATL-LAX has one outside the pool; DEN-LAX none in it
    con.execute(
        "CREATE TABLE route_counts AS SELECT * FROM (VALUES ('ATL-LAX', 3), ('DEN-LAX', 1)) "
        "AS t(route, n)"
    )
    categories = {"carrier": ["AA", "DL"], "route": ["ATL-LAX"]}
    passed = {"train_before_test": True, "train_only_statistics": True}
    assert bts.data_checks(con, "ok", categories) == passed

    con.execute("CREATE TABLE late AS SELECT * FROM ok")
    con.execute("UPDATE late SET flight_date = TIMESTAMP '2025-12-05' WHERE carrier = 1")
    assert not bts.data_checks(con, "late", categories)["train_before_test"]

    for wrong in (2.0, 4.0):  # counted on the pool rows only; with the test flight
        con.execute("CREATE OR REPLACE TABLE miscounted AS SELECT * FROM ok")
        con.execute(f"UPDATE miscounted SET route_freq = {wrong} WHERE route_label = 'ATL-LAX'")
        assert not bts.data_checks(con, "miscounted", categories)["train_only_statistics"]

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


# ---- nowcast ---------------------------------------------------------------------------------

LEAD, WINDOW = 120, 180
NOWCAST = {"lead_minutes": LEAD, "window_minutes": WINDOW}
NOWCAST_PARAMS = {"train_months": {"start": "2025-11", "end": "2025-11"}, "nowcast": NOWCAST}
# UTC offsets in minutes (no DST change in the synthetic days); GUM lies across the date line
TZ = {"ATL": -300, "BOS": -300, "ORD": -360, "DEN": -420, "LAX": -480, "HNL": -600, "GUM": 600}
MAINLAND, CARRIERS = ["ATL", "ORD", "DEN", "LAX"], ["AA", "DL", "UA"]
NOWCAST_DAYS = [date(2025, 11, d) for d in (28, 29, 30)] + [date(2025, 12, d) for d in (1, 2)]
NOV29, NOV30 = date(2025, 11, 29), date(2025, 11, 30)
# Hand-made flights at BOS, which no other flight touches: day, carrier, number, origin, dest,
# scheduled departure (minute of the day, 1440 = "2400"), scheduled minutes in the air,
# DepDelay, ArrDelay (None = missing), flags. BOS and ATL share a clock.
BOS_SCENARIO = [
    # the row under test: AA 500 at 10:00, so t_cut = 08:00 and its windows are [05:00, 08:00)
    (NOV29, "AA", 500, "BOS", "ORD", 600, 150, 0.0, 0.0, {}),
    (NOV29, "AA", 501, "BOS", "ATL", 300, 130, 10.0, 5.0, {}),  # at the window start: departed
    (NOV29, "AA", 502, "BOS", "ATL", 480, 130, 0.0, 0.0, {}),  # scheduled at t_cut: outside
    (NOV29, "DL", 601, "BOS", "ATL", 479, 130, 1.0, 0.0, {}),  # departs at t_cut: not departed
    (NOV29, "DL", 602, "BOS", "ATL", 478, 130, 1.0, 0.0, {}),  # departs 07:59: departed
    (NOV29, "AA", 503, "BOS", "ATL", 299, 130, 0.0, 0.0, {}),  # before the window
    (NOV29, "AA", 504, "BOS", "ATL", 360, 130, 5.0, None, {"cancelled": True}),  # pushed back
    (NOV29, "UA", 701, "BOS", "ATL", 390, 130, None, None, {"cancelled": True}),
    (NOV29, "AA", 505, "BOS", "ATL", 405, 130, 0.0, None, {"diverted": True}),  # departed
    (NOV29, "AA", 506, "BOS", "ATL", 420, 130, 120.0, 120.0, {}),  # departs 09:00
    # arrivals at BOS from ATL, scheduled 120 minutes after their departure
    (NOV29, "AA", 511, "ATL", "BOS", 180, 120, 0.0, -5.0, {}),  # 05:00, arrives 04:55
    (NOV29, "DL", 611, "ATL", "BOS", 360, 120, 0.0, 0.0, {}),  # 08:00 = t_cut: outside
    (NOV29, "AA", 512, "ATL", "BOS", 330, 120, 30.0, 30.0, {}),  # 07:30, arrives at t_cut
    (NOV29, "UA", 711, "ATL", "BOS", 300, 120, 0.0, None, {"diverted": True}),  # 07:00
    (NOV29, "AA", 513, "ATL", "BOS", 240, 120, None, None, {"cancelled": True}),  # 06:00
    (NOV29, "DL", 612, "ATL", "BOS", 255, 120, 15.0, 15.0, {}),  # 06:15, arrives 06:30
    (NOV29, "AA", 514, "ATL", "BOS", 179, 120, 0.0, 0.0, {}),  # 04:59: before the window
    # across midnight and the 2400 convention
    (NOV29, "AA", 521, "BOS", "ATL", 1350, 130, 20.0, 20.0, {}),  # 22:30, departs 22:50
    (NOV29, "AA", 522, "BOS", "ATL", 1440, 130, 0.0, 0.0, {}),  # "2400": Nov 30 00:00
    (NOV30, "AA", 523, "BOS", "ATL", 60, 130, 0.0, 0.0, {}),  # windows Nov 29 20:00-23:00
    (NOV30, "AA", 524, "BOS", "ATL", 121, 130, 0.0, 0.0, {}),  # windows Nov 29 21:01-00:01
]


def hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}{minutes % 60:02d}"  # 1440 -> "2400"


def minutes_of(text: str) -> int:
    return int(text[:2]) * 60 + int(text[2:])


def nowcast_flight(day, carrier, number, origin, dest, dep, elapsed, dep_delay, arr_delay, **flags):
    """A BTS row whose scheduled arrival fits the airports' clocks (TZ); flags: cancelled,
    diverted (True or absent)."""
    arr = (dep + elapsed + TZ[dest] - TZ[origin]) % 1440

    def actual(scheduled: int, delay: float | None) -> str | None:
        return None if delay is None else hhmm((scheduled + int(delay)) % 1440)

    return {
        "Year": day.year,
        "Month": day.month,
        "FlightDate": day,
        "Reporting_Airline": carrier,
        "Tail_Number": "" if flags.get("cancelled") else f"N{number}",
        "Flight_Number_Reporting_Airline": str(number),
        "Origin": origin,
        "OriginState": STATES[origin],
        "Dest": dest,
        "DestState": STATES[dest],
        "CRSDepTime": hhmm(dep),
        "DepTime": actual(dep, dep_delay),
        "DepDelay": dep_delay,
        "TaxiOut": None,
        "WheelsOff": None,
        "CRSArrTime": hhmm(arr),
        "ArrTime": actual(arr, arr_delay),
        "ArrDelay": arr_delay,
        "Cancelled": float(flags.get("cancelled", False)),
        "CancellationCode": "B" if flags.get("cancelled") else "",
        "Diverted": float(flags.get("diverted", False)),
        "CRSElapsedTime": float(elapsed),
        "ActualElapsedTime": None,
        "AirTime": None,
        "Distance": 500.0,
        "CarrierDelay": None,
    }


def nowcast_world(seed: int = 0, per_day: int = 120) -> dict[tuple[int, int], list[dict]]:
    """Nov 28-30 (train) and Dec 1-2 (test) 2025: random flights between four airports on three
    clocks (delays, cancellations with and without a push-back, diversions, 2400 departures),
    daily flights across the date line (GUM-HNL lands the day before on HNL's clock), late HNL
    departures whose windows hold them, and BOS_SCENARIO."""
    rng = random.Random(seed)
    rows, keys = [], set()

    def add(day, carrier, origin, dest, dep, elapsed, dep_delay, arr_delay, **flags):
        if (day, carrier, origin, dest, dep) not in keys:  # one flight per output-row key
            keys.add((day, carrier, origin, dest, dep))
            number = 1000 + len(rows)
            flight = (day, carrier, number, origin, dest, dep, elapsed, dep_delay, arr_delay)
            rows.append(nowcast_flight(*flight, **flags))

    for day in NOWCAST_DAYS:
        for _ in range(per_day):
            origin, dest = rng.sample(MAINLAND, 2)
            flight = (day, rng.choice(CARRIERS), origin, dest, rng.randrange(0, 1441))
            elapsed, u = rng.randrange(60, 300), rng.random()
            if u < 0.08:  # cancelled, a third of them after a recorded push-back
                pushed = float(rng.randrange(0, 30)) if rng.random() < 1 / 3 else None
                add(*flight, elapsed, pushed, None, cancelled=True)
            elif u < 0.11:
                add(*flight, elapsed, float(rng.randrange(-5, 60)), None, diverted=True)
            else:
                delay = float(rng.choice([rng.randrange(-10, 15), rng.randrange(-10, 240)]))
                add(*flight, elapsed, delay, delay + rng.randrange(-20, 30))
        add(day, "UA", "GUM", "HNL", 460, 435, 0.0, -11.0)  # arrives 18:55 the day before
        add(day, "UA", "HNL", "GUM", 780, 480, 5.0, 0.0)
        for carrier, dep in (("AA", 1260), ("DL", 1350), ("UA", 1435)):
            add(day, carrier, "HNL", "LAX", dep, 330, 10.0, 5.0)
        add(day, "AA", "LAX", "HNL", 480, 360, 0.0, 0.0)
    for *flight, flags in BOS_SCENARIO:
        rows.append(nowcast_flight(*flight, **flags))
    return {(2025, m): [r for r in rows if r["Month"] == m] for m in (11, 12)}


def flight_key(day, carrier, origin, dest, dep_minute) -> str:
    return f"{day}|{carrier}|{origin}|{dest}|{int(dep_minute)}"


def brute_force_nowcast(rows: list[dict], lead: int, window: int) -> pd.DataFrame:
    """The nowcast features of every flight in `rows`, written from the definitions: datetimes
    on each airport's own clock (arrivals from the known UTC offsets TZ), actual = scheduled +
    delay, windows [t_cut - window, t_cut) by scheduled time; one row per flight_key."""
    frame = pd.DataFrame(rows)
    day = pd.to_datetime(frame["FlightDate"]).to_numpy().astype("datetime64[m]")
    dep = day + frame["CRSDepTime"].map(minutes_of).to_numpy().astype("timedelta64[m]")
    shift = frame["CRSElapsedTime"] + frame["Dest"].map(TZ) - frame["Origin"].map(TZ)
    arr = dep + shift.to_numpy().astype(np.int64).astype("timedelta64[m]")
    dep_delay, arr_delay = (frame[c].astype(float).to_numpy() for c in ("DepDelay", "ArrDelay"))

    def late(delays: np.ndarray) -> np.ndarray:
        return pd.to_timedelta(delays, unit="min").to_numpy().astype("timedelta64[m]")  # NaT

    dep_act, arr_act = dep + late(dep_delay), arr + late(arr_delay)
    origin, dest, carrier = (frame[c].to_numpy() for c in ("Origin", "Dest", "Reporting_Airline"))
    records = {}
    for i, row in frame.iterrows():
        t_cut = dep[i] - np.timedelta64(lead, "m")
        start = t_cut - np.timedelta64(window, "m")
        record = {}
        departing = (origin == origin[i]) & (dep >= start) & (dep < t_cut)
        for prefix, mask in (("o", departing), ("c", departing & (carrier == carrier[i]))):
            done, pending = mask & (dep_act < t_cut), mask & ~(dep_act < t_cut)
            waits = (t_cut - dep[pending]) / np.timedelta64(1, "m")
            record |= {
                f"{prefix}_dep_sched_n": mask.sum(),
                f"{prefix}_dep_notdep_n": pending.sum(),
                f"{prefix}_dep_notdep_frac": pending.sum() / mask.sum() if mask.any() else np.nan,
                f"{prefix}_dep_delay_mean": dep_delay[done].mean() if done.any() else np.nan,
                f"{prefix}_dep_delay_max": dep_delay[done].max() if done.any() else np.nan,
                f"{prefix}_dep_wait_mean": waits.mean() if pending.any() else np.nan,
            }
        arriving = (dest == origin[i]) & (arr >= start) & (arr < t_cut)
        arrived, missing = arriving & (arr_act < t_cut), arriving & ~(arr_act < t_cut)
        record |= {
            "o_arr_sched_n": arriving.sum(),
            "o_arr_notarr_n": missing.sum(),
            "o_arr_notarr_frac": missing.sum() / arriving.sum() if arriving.any() else np.nan,
            "o_arr_delay_mean": arr_delay[arrived].mean() if arrived.any() else np.nan,
        }
        key = (row.FlightDate, row.Reporting_Airline, row.Origin, row.Dest)
        records[flight_key(*key, minutes_of(row.CRSDepTime))] = record
    return pd.DataFrame.from_dict(records, orient="index")[bts.NOWCAST_FEATURES]


def keyed_output(pool: pd.DataFrame, test: pd.DataFrame, categories) -> pd.DataFrame:
    """Pool and test rows, labelled and indexed by flight_key."""
    out = pd.concat([with_labels(pool, categories), with_labels(test, categories)])
    parts = (out.flight_date.dt.date, out.carrier_label, out.origin_label, out.dest_label)
    out.index = [flight_key(*k) for k in zip(*parts, out.crs_dep_minute_of_day, strict=True)]
    return out


def assert_nowcast_equal(ours: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Counts exactly, means and ratios up to float32 rounding, the same NaN pattern."""
    expected = expected.loc[ours.index]
    for name in bts.NOWCAST_FEATURES:
        got, want = ours[name].to_numpy(np.float64), expected[name].to_numpy(np.float64)
        assert np.array_equal(np.isnan(got), np.isnan(want)), name
        if name.endswith("_n"):
            np.testing.assert_array_equal(got, want, err_msg=name)
        else:
            np.testing.assert_allclose(got, want, rtol=1e-6, err_msg=name)


@pytest.fixture(scope="module")
def nowcast_run(tmp_path_factory):
    """The nowcast world prepared once, with its own checksum file."""
    root = tmp_path_factory.mktemp("nowcast")
    data = nowcast_world()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(common, "CHECKSUMS_DIR", root / "checksums")
        write_rows(root / "raw", data)
        pool, test, meta, categories = run_prepare(root / "raw", root / "out", **NOWCAST_PARAMS)
    rows = data[2025, 11] + data[2025, 12]
    return SimpleNamespace(rows=rows, pool=pool, test=test, meta=meta, categories=categories)


def test_nowcast_layout_meta_and_checks(nowcast_run):
    pool, test, meta = nowcast_run.pool, nowcast_run.test, nowcast_run.meta
    assert bts.PREP_VERSION == 2 and meta.prep_version == 2
    assert meta.features == [*bts.FEATURES, *bts.NOWCAST_FEATURES]
    assert list(pool.columns) == [
        ROW_ID,
        *meta.features,
        "arr_delay_min",
        "cancelled",
        "flight_date",
    ]
    for name in bts.NOWCAST_FEATURES:
        assert pool[name].dtype == np.float32 and test[name].dtype == np.float32
    assert len(pool) + len(test) == len(nowcast_run.rows)
    assert meta.params["nowcast"] == NOWCAST
    checks = meta.leakage_checks
    assert list(checks) == [
        "features_known_before_departure",
        "nowcast_events_scanned",
        "nowcast_windows_before_cutoff",
        "nowcast_time_travel",
        "nowcast_rows_written",
        "train_before_test",
        "train_only_statistics",
    ]
    assert all(bts.passed(result) for result in checks.values())
    events = checks["nowcast_events_scanned"]  # every loaded flight (here all are rows)
    assert events["flights"] == len(pool) + len(test) and not any(events["differing"].values())
    assert events["ids"] == {"airport": True, "carrier": True}
    written = checks["nowcast_rows_written"]
    assert written["rows"] == written["joined_rows"] == written["distinct_rows"]
    assert written["rows"] == len(pool) + len(test) == written["sampled_rows"]
    assert written["sampled_differ"] == 0
    windows = checks["nowcast_windows_before_cutoff"]
    assert windows["rows"] == len(pool) + len(test) and windows["pairs"] > 5 * windows["rows"]
    assert windows["own_flight"] == windows["at_or_after_cutoff"] == windows["outside_window"] == 0
    travel = checks["nowcast_time_travel"]
    assert travel["rows"] == len(pool) + len(test)  # fewer rows than NOWCAST_CHECK_ROWS: all
    assert travel["recomputed_differs"] == travel["future_rewritten_changed"] == 0
    for kind in ("departure", "arrival"):
        assert travel[f"past_{kind}_removed_rows"] > len(pool) / 2
        assert travel[f"past_{kind}_removed_changed"] == travel[f"past_{kind}_removed_rows"]
    notes = "\n".join(meta.notes)
    # the Dec 1 GUM-HNL flight lands at 18:55 on Nov 30 on HNL's clock, inside the windows of
    # the three late HNL departures that evening
    assert "Train rows whose nowcast windows hold flights dated in the test period: 3" in notes
    assert "Nowcast windows starting before the first loaded day 2025-11-28" in notes


def test_nowcast_features_match_a_brute_force_from_the_definitions(nowcast_run):
    ours = keyed_output(nowcast_run.pool, nowcast_run.test, nowcast_run.categories)
    expected = brute_force_nowcast(nowcast_run.rows, LEAD, WINDOW)
    assert ours.index.is_unique and sorted(ours.index) == sorted(expected.index)
    assert_nowcast_equal(ours, expected)
    # the edge cases occur: empty windows, windows across midnight, cancellations with a
    # push-back inside a window, diversions, the date line
    assert (ours.o_dep_sched_n == 0).any() and ours.o_dep_delay_mean.isna().any()
    assert (ours.c_dep_sched_n < ours.o_dep_sched_n).any()


def test_nowcast_windows_by_hand(nowcast_run):
    ours = keyed_output(nowcast_run.pool, nowcast_run.test, nowcast_run.categories)

    def features(*key):  # day, carrier, origin, dest, scheduled departure (minute of the day)
        return ours.loc[flight_key(*key), bts.NOWCAST_FEATURES]

    row = features(NOV29, "AA", "BOS", "ORD", 600)  # t_cut 08:00, windows [05:00, 08:00)
    expected = {
        # 501, 504 (pushed back, then cancelled), 505 (diverted) and DL 602 departed; DL 601
        # (at t_cut), UA 701 (cancelled) and 506 (09:00) not: 7 scheduled, 3 not departed
        "o_dep_sched_n": 7,
        "o_dep_notdep_n": 3,
        "o_dep_notdep_frac": 3 / 7,
        "o_dep_delay_mean": (10 + 5 + 0 + 1) / 4,
        "o_dep_delay_max": 10,
        "o_dep_wait_mean": (1 + 90 + 60) / 3,
        "c_dep_sched_n": 4,  # AA only: 501, 504, 505, 506
        "c_dep_notdep_n": 1,
        "c_dep_notdep_frac": 0.25,
        "c_dep_delay_mean": 5,
        "c_dep_delay_max": 10,
        "c_dep_wait_mean": 60,
        # 511 and DL 612 arrived; 512 (at t_cut), UA 711 (diverted), 513 (cancelled) not
        "o_arr_sched_n": 5,
        "o_arr_notarr_n": 3,
        "o_arr_notarr_frac": 0.6,
        "o_arr_delay_mean": 5,
    }
    assert row.to_dict() == pytest.approx(expected, rel=1e-6)

    across_midnight = features(NOV30, "AA", "BOS", "ATL", 60)  # windows Nov 29 20:00-23:00
    assert across_midnight.o_dep_sched_n == 1 and across_midnight.o_dep_delay_max == 20
    assert across_midnight.o_dep_notdep_frac == 0 and np.isnan(across_midnight.o_dep_wait_mean)
    with_2400 = features(NOV30, "AA", "BOS", "ATL", 121)  # windows Nov 29 21:01 - Nov 30 00:01
    assert (with_2400.o_dep_sched_n, with_2400.o_dep_notdep_n) == (2, 0)  # 22:30 and "2400"
    assert with_2400.o_dep_delay_mean == 10
    empty = features(NOV29, "AA", "BOS", "ATL", 1440)  # "2400": windows Nov 29 19:00-22:00
    counts = [name for name in bts.NOWCAST_FEATURES if name.endswith("_n")]
    assert (empty[counts] == 0).all() and empty.drop(counts).isna().all()


def test_nowcast_counts_all_flights_not_just_the_samples(tmp_path):
    data = write_rows(tmp_path / "raw", nowcast_world())
    caps = {"max_train_pool_rows": 100, "test_rows": 50}
    pool, test, meta, categories = run_prepare(
        tmp_path / "raw", tmp_path / "out", **NOWCAST_PARAMS | caps
    )
    assert (len(pool), len(test)) == (100, 50)
    expected = brute_force_nowcast(data[2025, 11] + data[2025, 12], LEAD, WINDOW)
    assert_nowcast_equal(keyed_output(pool, test, categories), expected)
    assert meta.leakage_checks["nowcast_time_travel"]["rows"] == 150


def test_nowcast_features_ignore_outcomes_unknown_at_the_cutoff():
    """Time travel on the function itself: rewrite every outcome not known at a cutoff T (one
    clock for all flights here); rows with t_cut <= T keep every feature, bit for bit."""
    rng = np.random.default_rng(1)
    n = 3000
    origin = rng.integers(0, 5, n)
    dep = rng.integers(2 * 1440, 5 * 1440, n)
    dep_delay = np.where(rng.random(n) < 0.1, np.nan, rng.integers(-15, 240, n))
    events = {
        "origin": origin,
        "dest": (origin + rng.integers(1, 5, n)) % 5,
        "carrier": rng.integers(0, 3, n),
        "dep_sched": dep,
        "arr_sched": dep + rng.integers(40, 400, n),
        "dep_delay": dep_delay,
        "arr_delay": np.where(rng.random(n) < 0.05, np.nan, dep_delay + rng.integers(-20, 30, n)),
    }
    queries = {k: events[k] for k in ("origin", "carrier", "dep_sched")} | {"event": np.arange(n)}
    audit = dict.fromkeys(("pairs", "own_flight", "at_or_after_cutoff", "outside_window"), 0)
    before = bts.nowcast_features(events, queries, LEAD, WINDOW, audit)
    assert audit["pairs"] > n and audit["own_flight"] == 0
    assert audit["at_or_after_cutoff"] == audit["outside_window"] == 0

    def rewrite_unknown(cutoff: int) -> dict:
        out = dict(events)
        for kind in ("dep", "arr"):
            sched, delay = events[f"{kind}_sched"], events[f"{kind}_delay"].copy()
            unknown = ~(sched + delay < cutoff)  # not departed (arrived) before the cutoff
            cancel = rng.random(n) < 0.3
            anything = rng.integers(-60, 600, n).astype(float)  # may even be before the cutoff
            later = cutoff - sched + rng.integers(0, 600, n)  # at the cutoff or after it
            new = np.where(cancel, np.nan, np.where(sched >= cutoff, anything, later))
            delay[unknown] = new[unknown]
            out[f"{kind}_delay"] = delay
        return out

    for cutoff in (2 * 1440 + 600, 3 * 1440, 3 * 1440 + 7, 4 * 1440 + 1000):
        after = bts.nowcast_features(rewrite_unknown(cutoff), queries, LEAD, WINDOW)
        known = dep - LEAD <= cutoff
        for name in bts.NOWCAST_FEATURES:
            assert np.array_equal(before[name][known], after[name][known], equal_nan=True), name
        changed = ~np.isclose(before["o_dep_notdep_n"], after["o_dep_notdep_n"])
        assert changed[~known].any()  # the rewrite does reach later rows

    # and the past matters: removing one departure before t_cut changes that row
    row = int(np.flatnonzero(before["o_dep_notdep_n"] < before["o_dep_sched_n"])[0])
    t_cut = dep[row] - LEAD
    window = (origin == origin[row]) & (dep >= t_cut - WINDOW) & (dep < t_cut)
    departed = np.flatnonzero(window & (dep + dep_delay < t_cut))
    removed = dict(events, dep_delay=events["dep_delay"].copy())
    removed["dep_delay"][departed[0]] = np.nan
    again = bts.nowcast_features(removed, queries, LEAD, WINDOW)
    assert again["o_dep_notdep_n"][row] == before["o_dep_notdep_n"][row] + 1


def test_nowcast_chunking_does_not_change_the_features(monkeypatch):
    rng = np.random.default_rng(2)
    n = 500
    dep = rng.integers(2 * 1440, 3 * 1440, n)
    events = {
        "origin": rng.integers(0, 2, n),
        "dest": rng.integers(2, 4, n),
        "carrier": rng.integers(-1, 2, n),  # -1: missing carrier
        "dep_sched": np.where(rng.random(n) < 0.02, -1, dep),  # -1: missing time
        "arr_sched": dep + 90,
        "dep_delay": np.where(rng.random(n) < 0.1, np.nan, rng.integers(-5, 90, n)),
        "arr_delay": rng.integers(-5, 90, n).astype(float),
    }
    queries = {k: events[k] for k in ("origin", "carrier", "dep_sched")} | {"event": np.arange(n)}
    whole = bts.nowcast_features(events, queries, LEAD, WINDOW)
    monkeypatch.setattr(bts, "MAX_PAIRS", 7)
    monkeypatch.setattr(bts, "QUERY_BLOCK", 33)
    chunked = bts.nowcast_features(events, queries, LEAD, WINDOW)
    for name in bts.NOWCAST_FEATURES:
        assert np.array_equal(whole[name], chunked[name], equal_nan=True), name
    no_time = events["dep_sched"] < 0
    assert np.isnan(whole["o_dep_sched_n"][no_time]).all()  # no time: nothing known
    no_carrier = (events["carrier"] < 0) & ~no_time
    assert np.isnan(whole["c_dep_sched_n"][no_carrier]).all()
    assert not np.isnan(whole["o_dep_sched_n"][no_carrier]).any()


def test_without_nowcast_the_schedule_features_are_unchanged(tmp_path, nowcast_run):
    """Without the nowcast block: the 19 schedule features with the same values, the old
    leakage checks, and DepDelay is never read (these archives lack it)."""
    no_departures = [c for c in HEADER if c not in ("DepTime", "DepDelay")]
    write_rows(tmp_path / "raw", nowcast_world(), header=no_departures)
    months = {"train_months": NOWCAST_PARAMS["train_months"]}
    pool, test, meta, categories = run_prepare(tmp_path / "raw", tmp_path / "out", **months)
    assert meta.features == bts.FEATURES
    assert meta.leakage_checks == {
        "features_known_before_departure": True,
        "train_before_test": True,
        "train_only_statistics": True,
    }
    assert not any("owcast" in note for note in meta.notes)
    columns = [ROW_ID, *bts.FEATURES, "arr_delay_min", "cancelled", "flight_date"]
    pd.testing.assert_frame_equal(pool, nowcast_run.pool[columns])
    pd.testing.assert_frame_equal(test, nowcast_run.test[[*columns, TEST_WEIGHT]])
    assert categories == nowcast_run.categories
    with pytest.raises(duckdb.Error, match="DepDelay"):  # the nowcast does need DepDelay
        run_prepare(tmp_path / "raw", tmp_path / "with_nowcast", **NOWCAST_PARAMS)


@pytest.mark.parametrize(
    "leak, failing",
    [
        ("window_includes_the_cutoff", "nowcast_windows_before_cutoff"),
        ("window_includes_the_own_flight", "nowcast_windows_before_cutoff"),
        ("departed_at_the_cutoff", "nowcast_time_travel"),
        ("cancelled_flights_never_depart", "nowcast_events_scanned"),
        ("cancelled_flights_leave_their_airport", "nowcast_events_scanned"),
        ("rows_shifted_after_the_checks", "nowcast_rows_written"),
    ],
)
def test_a_leaky_nowcast_fails_the_preparation(tmp_path, monkeypatch, leak, failing):
    window = bts.EventIndex.window
    build_events, block_table = bts._nowcast_events, bts._block_table

    def cancelled_into(name: str, value: float) -> None:
        """The event arrays read the Cancelled flag (an edit of the query that builds them,
        not of the scanned SQL): every check that recomputes from those arrays agrees."""

        def leaky(con):
            events, n_train = build_events(con)
            flag = con.sql("SELECT cancelled FROM featured ORDER BY is_test, pos").fetchnumpy()
            leaked = np.where(flag["cancelled"] == 1, value, events[name])
            events[name] = leaked.astype(events[name].dtype)
            return events, n_train

        monkeypatch.setattr(bts, "_nowcast_events", leaky)

    if leak == "window_includes_the_cutoff":  # [t_cut - W, t_cut]

        def leaky(self, group, t_cut, width):
            lo, _ = window(self, group, t_cut, width)
            top = (np.asarray(group, np.int64) << bts.TIME_BITS) + t_cut
            return lo, np.searchsorted(self.key, top, side="right")

        monkeypatch.setattr(bts.EventIndex, "window", leaky)
    elif leak == "window_includes_the_own_flight":  # [t_cut - W, t_cut + L]
        monkeypatch.setattr(
            bts.EventIndex,
            "window",
            lambda self, group, t_cut, width: window(
                self, group, t_cut + LEAD + 1, width + LEAD + 1
            ),
        )
    elif leak == "departed_at_the_cutoff":  # a time-travel leak the windows cannot see
        monkeypatch.setattr(
            bts.EventIndex,
            "happened",
            staticmethod(lambda sched, delay, t_cut: sched + delay <= t_cut),
        )
    elif leak == "cancelled_flights_never_depart":  # their push-back is dropped
        cancelled_into("dep_delay", np.nan)
    elif leak == "cancelled_flights_leave_their_airport":  # out of every window
        cancelled_into("origin", -1)
    else:  # the features of each block land one row off once they were checked
        monkeypatch.setattr(
            bts,
            "_block_table",
            lambda is_test, pos, features: block_table(is_test, np.roll(pos, 1), features),
        )
    monkeypatch.setattr(bts, "NOWCAST_CHECK_ROWS", {"pool": 300, "test": 100})
    write_rows(tmp_path / "raw", nowcast_world())
    with pytest.raises(bts.LeakageError, match=failing):
        run_prepare(tmp_path / "raw", tmp_path / "out", **NOWCAST_PARAMS)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == []


def test_the_nowcast_exception_is_narrow(tmp_path, monkeypatch):
    assert bts.source_check(nowcast=False) == bts.source_check(nowcast=True) == {}
    assert bts.forbidden_references(bts.NOWCAST_SCHEDULE_SQL) == {}
    assert bts.forbidden_references(bts.NOWCAST_OUTCOME_SQL) == bts.NOWCAST_EXCEPTION
    for table, column, sql in [
        (
            "NOWCAST_OUTCOME_SQL",
            "nc_dep_delay",
            "CASE WHEN Cancelled = 1 THEN NULL ELSE DepDelay END",
        ),
        ("NOWCAST_SCHEDULE_SQL", "nc_dep_sched", "DepTime"),  # an actual time as the schedule
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(getattr(bts, table), column, sql)
            with pytest.raises(bts.LeakageError, match="features_known_before_departure"):
                bts.prepare(params(nowcast=NOWCAST), tmp_path / "no_archives", tmp_path / "o", "o")
            assert bts.source_check(nowcast=False) == {}  # only nowcast SQL is wrong
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    "spec",
    [
        {"lead_minutes": 120},
        {"lead_minutes": 120, "window_minutes": 180, "destination": True},
        {"lead_minutes": -1, "window_minutes": 180},
        {"lead_minutes": 120, "window_minutes": 0},
        {"lead_minutes": 120.0, "window_minutes": 180},
        {"lead_minutes": True, "window_minutes": 180},
        {"lead_minutes": 120, "window_minutes": 5000},
        "120",
    ],
)
def test_invalid_nowcast_parameters_fail_before_reading_data(tmp_path, spec):
    with pytest.raises(ValueError, match="nowcast"):
        bts.prepare(params(nowcast=spec), tmp_path / "no_archives", tmp_path / "out", "out")
    assert not (tmp_path / "out").exists()
    assert bts.nowcast_params(params()) is None and bts.nowcast_params(params(nowcast=None)) is None
    assert bts.nowcast_params(params(nowcast=NOWCAST)) == (LEAD, WINDOW)
