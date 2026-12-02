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
    nowcast: {lead_minutes: 120, window_minutes: 180}   # optional; absent: schedule features only

Targets
    arr_delay_min  regression, float32; NaN for cancelled or diverted flights
    cancelled      classification, int8 0/1
time_col = "flight_date"; group_col = None; cluster_col = "flight_date" (delays on one day are
correlated, e.g. by weather).

Features: FEATURES, then NOWCAST_FEATURES with `nowcast` (float32; categorical codes int32)
    schedule (19)  only what the published schedule says: calendar, distance to US holidays,
                   scheduled times, distance, carrier, airports, route, schedule congestion and
                   route_freq. Never actual times, delays, taxi times, delay causes, diversions
                   or wheels-on/off (see "Leakage guard").
    nowcast (16)   with `nowcast` only: the state of the origin airport at the prediction time
                   t_cut = scheduled departure - lead_minutes, from the recorded departures and
                   arrivals of other flights before t_cut (see "Nowcast").

Source: one zip per month (URL below; the month is not zero-padded) holding
"On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_<YYYY>_<M>.csv" and a readme.html.
The server throttles each connection to roughly 100-250 kB/s, so months download in parallel.

Schedule feature details
    days_to_nearest_us_holiday  signed days to the nearest observed US federal holiday: negative
                                before it, positive after it; a tie goes to the upcoming holiday.
    *_sched_*                   counts over every flight in the schedule of that day, cancelled
                                ones included (the schedule is published in advance).
                                dest_sched_arrs_same_hour groups by the scheduled departure date.
    route_freq                  scheduled flights on the route (origin-dest) in the whole train
                                period, cancelled ones included: a schedule count like the ones
                                above. It does not depend on the pool sample, so every sample size
                                sees the same value. Test rows get the train-period count; 0 for a
                                route without flights in the train period.
    categorical codes           sorted train-pool labels; -1 = missing or unseen in the pool.

Nowcast (L = lead_minutes, W = window_minutes; both configs: L = 120, W = 180)
    Times are minutes on one airport's local wall clock, and no comparison mixes two clocks:
    a row compares times on the clock of its origin O, for departures from O and arrivals at O.
        scheduled departure  FlightDate + CRSDepTime (hhmm; 2400 = 00:00 of the next day), on
                             the origin's clock
        scheduled arrival    scheduled departure + CRSElapsedTime + the clock difference the
                             schedule implies (CRSArrTime - CRSDepTime - CRSElapsedTime, reduced
                             to [-12 h, 12 h), and +-24 h for flights between GUM or SPN and the
                             other side of the date line), on the destination's clock. Without
                             CRSElapsedTime: the first CRSArrTime at or after the departure's
                             clock time
        actual               scheduled + DepDelay (departure) or + ArrDelay (arrival); none if
                             the delay is missing (no departure recorded; cancelled or diverted)
    The Cancelled and Diverted flags are never read: a cancelled flight with a recorded push-back
    counts as departed from then on, and a diverted flight never arrives.
    A row's windows hold the flights SCHEDULED in [t_cut - W, t_cut), out of every flight of the
    loaded months (train and test periods, not just the sampled rows); the row's own flight,
    scheduled at t_cut + L, is never one of them. A flight has departed (arrived) if its actual
    departure (arrival) is before t_cut, strictly.
    Departures from O:
        o_dep_sched_n      flights scheduled to depart in the window
        o_dep_notdep_n     of these, not departed (no departure recorded, or at or after t_cut:
                           a departure board at t_cut shows cancelled and late alike)
        o_dep_notdep_frac  o_dep_notdep_n / o_dep_sched_n
        o_dep_delay_mean   mean DepDelay of the departed
        o_dep_delay_max    max DepDelay of the departed
        o_dep_wait_mean    mean minutes from scheduled departure to t_cut of the not departed
        c_dep_*            the same six for the departures from O of the row's carrier
    Arrivals at O (scheduled arrival in the window):
        o_arr_sched_n, o_arr_notarr_n, o_arr_notarr_frac, o_arr_delay_mean (mean ArrDelay of the
        arrived)
    Empty sets give counts 0 and NaN for means, maxima and ratios. Approximations: wall clocks
    shift a lead by up to an hour on DST nights, and windows that reach back before the first
    loaded day lack the flights dated before it (the meta notes count those rows). Only across
    the date line can a flight dated in the test period be in a train row's window (GUM-HNL
    dated Dec 1 lands on Nov 30 on HNL's clock); it counts like any other, and the meta notes
    count those train rows.

Leakage guard (DatasetMeta.leakage_checks; if one fails: LeakageError and nothing written)
    features_known_before_departure  no FORBIDDEN_SOURCES column in the SQL of the schedule
        features nor, with `nowcast`, in NOWCAST_SCHEDULE_SQL. The one deliberate exception is
        NOWCAST_OUTCOME_SQL: DepDelay and ArrDelay, read only with `nowcast` and passed only to
        nowcast_features, which uses them only for the departures and arrivals of flights in a
        window that happened before t_cut. The check fails if that exception names any other
        column.
    nowcast_events_scanned  (nowcast) before any feature is computed, the event arrays it is
        computed from are compared, flight by flight, with a plain read of the columns whose SQL
        the check above scanned: equal scheduled times and delays (missing: -1 and NaN), and
        airport and carrier ids that name the labels one to one (-1 exactly for a missing
        label). So no edit of the query that builds them (_nowcast_events) can feed in
        anything else, such as the Cancelled flag, unnoticed by the checks that use them.
    nowcast_windows_before_cutoff  (nowcast) checked inside the aggregation, on every
        (row, flight) pair it uses for the output rows: the flight belongs to the row's airport
        (and carrier), is scheduled in [t_cut - W, t_cut), and is never the row's own flight.
    nowcast_time_travel  (nowcast) on a seeded sample of output rows (NOWCAST_CHECK_ROWS),
        nowcast_features recomputes the features from the flights at the row's airport within a
        day of its windows. They must equal the stored values, also after every outcome unknown
        at t_cut is rewritten at random: flights scheduled at or after t_cut (the row's own
        flight included) get any outcome, even one before t_cut; flights due before t_cut but not
        departed (arrived) by then are cancelled or depart (arrive) at t_cut or later; the end of
        each flight at another airport gets anything. They must change when one departure (or
        arrival) in the window that happened before t_cut is removed, in every sampled row whose
        window has one, and at least one row must have one.
    nowcast_rows_written  (nowcast) once the features are joined to the rows: every row is
        there exactly once, and the sampled rows' values, read back from the table by row, equal
        the values the time-travel check verified. So a row can never carry another flight's
        features (e.g. a later one's that day), or go missing, after the checks.
    train_before_test, train_only_statistics: see data_checks.
Not used: Tail_Number (missing for many cancelled flights, so it leaks the target; aircraft are
swapped on the day) and the flight number (an arbitrary id; it only orders rows).
Row order: rows are sorted by the flight key with every other SOURCE_COLUMNS column read as a
tie-breaker before samples are drawn and ROW_IDs assigned, so the output never depends on the
file order (with or without `nowcast`: the row order and the samples are the same).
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
import pyarrow.compute as pc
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
from .common import LeakageError, extract, verify_or_record
from .common import download as fetch

SOURCE = "bts"
PREP_VERSION = 2  # bump when prepare writes different data for the same params
URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
DOWNLOAD_WORKERS = 4
# DuckDB spills to disk beyond this. Peak RSS at 11.2M flights: ~3.6 GB; with `nowcast` ~6 GB
# (DuckDB keeps ~2.5 GB cached while the nowcast arrays, ~1.5 GB, are in memory).
DUCKDB_CONFIG = {"memory_limit": "2GB"}

# The CSV columns read without `nowcast`, with explicit types (BTS names). Every other column,
# actual times, delays and their causes, taxi times, diversions and tail numbers included, stays
# on disk.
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
    "ArrDelay": "DOUBLE",  # targets; with `nowcast` also NOWCAST_OUTCOME_SQL
    "Cancelled": "DOUBLE",  # this and the next: targets only
    "Diverted": "DOUBLE",
}
# Read only with `nowcast`, and used only through NOWCAST_OUTCOME_SQL.
NOWCAST_SOURCE_COLUMNS = {"DepDelay": "DOUBLE"}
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
ROUTE_LABEL = "Origin || '-' || Dest"
ROUTE_FREQ = "route_freq"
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
    # every scheduled flight of the train period on the route, not just the pool's
    ROUTE_FREQ: (
        f"CASE WHEN {ROUTE_LABEL} IS NULL THEN 0 "
        f"ELSE count(*) FILTER (WHERE NOT is_test) OVER (PARTITION BY {ROUTE_LABEL}) END"
    ),
}
CATEGORICAL_SQL = {  # label expressions; the int32 codes are built on the train pool
    "carrier": "Reporting_Airline",
    "origin": "Origin",
    "dest": "Dest",
    "route": ROUTE_LABEL,
    "origin_state": "OriginState",
    "dest_state": "DestState",
}
FEATURES = [*NUMERIC_SQL, *CATEGORICAL_SQL]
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

# ---- nowcast (see the module docstring) ------------------------------------------------------
NOWCAST_FEATURES = [
    "o_dep_sched_n",
    "o_dep_notdep_n",
    "o_dep_notdep_frac",
    "o_dep_delay_mean",
    "o_dep_delay_max",
    "o_dep_wait_mean",
    "c_dep_sched_n",
    "c_dep_notdep_n",
    "c_dep_notdep_frac",
    "c_dep_delay_mean",
    "c_dep_delay_max",
    "c_dep_wait_mean",
    "o_arr_sched_n",
    "o_arr_notarr_n",
    "o_arr_notarr_frac",
    "o_arr_delay_mean",
]
NOWCAST_KINDS = ("o_dep", "c_dep", "o_arr")  # feature name prefixes, in NOWCAST_FEATURES order
NOWCAST_KEYS = ("lead_minutes", "window_minutes")
NOWCAST_MAX_MINUTES = 3 * 1440  # upper bound of lead and window
DAY = 1440  # minutes
# Minute 0 of every airport's clock is midnight this many days before the first loaded day: with
# lead and window up to NOWCAST_MAX_MINUTES, the earliest time any window or check looks at,
# t_cut - window - 1 day, stays >= 0.
NOWCAST_EPOCH_DAYS = 7
NOWCAST_COLUMN_PREFIX = "nc_"  # timeline columns of the work tables, never written
DATELINE = "('GUM', 'SPN')"  # west of the date line: their clocks are a day ahead of the US
_DEP_MIN = "(CRSDepTime // 100 * 60 + CRSDepTime % 100)"  # 2400 -> 1440: next day 00:00
_ARR_MIN = "(CRSArrTime // 100 * 60 + CRSArrTime % 100)"
_DAY_START = "(FlightDate - DATE '{epoch}') * 1440"
_GAP = f"((({_ARR_MIN} - {_DEP_MIN} - CAST(CRSElapsedTime AS INTEGER)) % 1440 + 1440) % 1440)"
_CLOCK_DIFFERENCE = (
    f"(CASE WHEN {_GAP} >= 720 THEN {_GAP} - 1440 ELSE {_GAP} END"
    f" + CASE WHEN Dest IN {DATELINE} AND Origin NOT IN {DATELINE} THEN 1440"
    f" WHEN Origin IN {DATELINE} AND Dest NOT IN {DATELINE} THEN -1440 ELSE 0 END)"
)
# Scheduled times in minutes since {epoch} 00:00 on the airport's own clock. Scanned for
# forbidden columns like the features.
NOWCAST_SCHEDULE_SQL = {
    "nc_dep_sched": f"{_DAY_START} + {_DEP_MIN}",  # origin clock
    "nc_arr_sched": (  # destination clock
        f"CASE WHEN CRSElapsedTime IS NULL THEN {_DAY_START} + {_ARR_MIN}"
        f" + CASE WHEN {_ARR_MIN} < {_DEP_MIN} THEN 1440 ELSE 0 END"
        f" ELSE {_DAY_START} + {_DEP_MIN} + CAST(CRSElapsedTime AS INTEGER)"
        f" + {_CLOCK_DIFFERENCE} END"
    ),
}
# THE leakage exception: outcomes, used only by nowcast_features and only before t_cut.
NOWCAST_OUTCOME_SQL = {"nc_dep_delay": "DepDelay", "nc_arr_delay": "ArrDelay"}
NOWCAST_EXCEPTION = {"nc_dep_delay": ["DepDelay"], "nc_arr_delay": ["ArrDelay"]}
TIME_BITS = 32  # event key = group << TIME_BITS | scheduled minute
TIME_MASK = (1 << TIME_BITS) - 1
AIRPORT_BITS = 20  # carrier group = carrier << AIRPORT_BITS | airport
MAX_CARRIERS = 1 << (63 - TIME_BITS - AIRPORT_BITS)
MAX_PAIRS = 4_000_000  # (row, flight) pairs per aggregation step: bounds the memory
QUERY_BLOCK = 1_000_000  # rows per block of nowcast_features
NOWCAST_CHECK_ROWS = {"pool": 2000, "test": 1000}  # time-travel sample (all rows if fewer)
NOWCAST_CHECK_STREAM = 2  # RNG stream of that sample (0 = pool cap, 1 = test sample)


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


def nowcast_params(params: dict) -> tuple[int, int] | None:
    """(lead, window) in minutes from the optional `nowcast` parameter; None without it."""
    spec = params.get("nowcast")
    if spec is None:
        return None
    if not isinstance(spec, dict) or sorted(spec) != sorted(NOWCAST_KEYS):
        raise ValueError(f"dataset.nowcast needs exactly the keys {list(NOWCAST_KEYS)}: {spec!r}")
    values = []
    for key, low in zip(NOWCAST_KEYS, (0, 1), strict=True):
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"dataset.nowcast.{key} must be an integer: {value!r}")
        if not low <= value <= NOWCAST_MAX_MINUTES:
            raise ValueError(f"dataset.nowcast.{key} must be in [{low}, {NOWCAST_MAX_MINUTES}]")
        values.append(value)
    return values[0], values[1]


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


def source_check(nowcast: bool) -> dict[str, Any]:
    """Forbidden columns in the feature SQL (and the nowcast SQL); empty if the check passes.

    The nowcast outcomes (NOWCAST_OUTCOME_SQL) are the one exception: they must reference exactly
    the columns of NOWCAST_EXCEPTION.
    """
    scanned = {**NUMERIC_SQL, **CATEGORICAL_SQL, **(NOWCAST_SCHEDULE_SQL if nowcast else {})}
    offending: dict[str, Any] = forbidden_references(scanned)
    outcomes = forbidden_references(NOWCAST_OUTCOME_SQL)
    if nowcast and outcomes != NOWCAST_EXCEPTION:
        offending["nowcast outcomes beyond the exception"] = outcomes
    return offending


def uniform_sample(n_total: int, n: int | None, seed: int, stream: int) -> np.ndarray:
    """Positions of a uniform sample of n of n_total rows; all rows if n is None or >= n_total.

    `stream` keeps draws with the same seed independent: capping the pool never changes the
    test sample.
    """
    if n is None or n >= n_total:
        return np.arange(n_total, dtype=np.int64)
    return np.random.default_rng([seed, stream]).choice(n_total, size=n, replace=False)


# ---- nowcast computation ---------------------------------------------------------------------


def carrier_group(carrier: np.ndarray, airport: np.ndarray) -> np.ndarray:
    """Group id of (carrier, airport) for the c_dep features; -1 if either is missing."""
    carrier, airport = np.asarray(carrier, np.int64), np.asarray(airport, np.int64)
    known = (carrier >= 0) & (airport >= 0)
    return np.where(known, (carrier << AIRPORT_BITS) | airport, -1)


class EventIndex:
    """Departures (or arrivals) sorted by (group, scheduled minute), for window lookups.

    group is the airport (or the carrier group); flights with a missing group or time are left
    out. `event` maps every position back to the flight's row in the events arrays.
    """

    def __init__(self, group: np.ndarray, sched: np.ndarray, delay: np.ndarray) -> None:
        group, sched = np.asarray(group), np.asarray(sched)
        event = np.flatnonzero((group >= 0) & (sched >= 0))
        key = group[event].astype(np.int64) << TIME_BITS
        key |= sched[event]
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        del key
        event = event[order]
        del order
        self.event = event.astype(np.int32 if len(group) < 2**31 else np.int64)
        del event
        # float32 holds BTS delays (whole minutes) exactly
        self.delay = np.asarray(delay, np.float32)[self.event]

    def window(
        self, group: np.ndarray, t_cut: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions [lo, hi) of the flights of `group` scheduled in [t_cut - width, t_cut)."""
        base = np.asarray(group, np.int64) << TIME_BITS
        lo = np.searchsorted(self.key, base + (t_cut - width), side="left")
        hi = np.searchsorted(self.key, base + t_cut, side="left")
        return lo, hi

    def events(self, group: int, start: int, stop: int) -> np.ndarray:
        """Rows (in the events arrays) of the flights of `group` scheduled in [start, stop)."""
        lo, hi = self.window(np.array([group]), np.array([stop]), stop - start)
        return self.event[lo[0] : hi[0]]

    @staticmethod
    def happened(sched: np.ndarray, delay: np.ndarray, t_cut: np.ndarray) -> np.ndarray:
        """Departed (arrived) before t_cut: actual = scheduled + delay; NaN delay: never."""
        return sched + delay < t_cut


class NowcastIndex:
    """The three event indexes of the nowcast features: departures by origin, departures by
    (carrier, origin) and arrivals by destination.

    events: one entry per flight, arrays of equal length: origin, dest, carrier (int ids, -1 =
    missing), dep_sched, arr_sched (minutes on the origin's and on the destination's clock, -1 =
    missing), dep_delay, arr_delay (minutes, NaN = no departure / arrival recorded).
    """

    def __init__(self, events: dict[str, np.ndarray]) -> None:
        origin, dest, carrier = (np.asarray(events[k]) for k in ("origin", "dest", "carrier"))
        if len(origin):
            if max(origin.max(), dest.max()) >= 1 << AIRPORT_BITS or carrier.max() >= MAX_CARRIERS:
                raise ValueError("Too many airports or carriers for the nowcast event keys")
            if max(np.max(events["dep_sched"]), np.max(events["arr_sched"])) >= 1 << 31:
                raise ValueError("Scheduled times out of range for the nowcast event keys")
        dep = (events["dep_sched"], events["dep_delay"])
        self.o_dep = EventIndex(origin, *dep)
        self.c_dep = EventIndex(carrier_group(carrier, origin), *dep)
        self.o_arr = EventIndex(dest, events["arr_sched"], events["arr_delay"])

    def features(
        self,
        queries: dict[str, np.ndarray],
        lead: int,
        window: int,
        audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """NOWCAST_FEATURES (float32 arrays) of the query rows.

        queries: origin, carrier, dep_sched of each row (ids and clock as in `events`), and
        `event`: the row's own flight in `events` (-1 if it is none of them). Rows with a missing
        origin or departure time get NaN everywhere; a missing carrier, NaN for c_dep_*.
        audit: if given, its counters pairs, own_flight, at_or_after_cutoff and outside_window
        grow by the (row, flight) pairs aggregated (check nowcast_windows_before_cutoff).
        """
        n = len(queries["dep_sched"])
        out = {name: np.full(n, np.nan, dtype=np.float32) for name in NOWCAST_FEATURES}
        for start in range(0, n, QUERY_BLOCK):
            block = slice(start, min(start + QUERY_BLOCK, n))
            origin, carrier, dep, own = (
                np.asarray(queries[k][block], np.int64)
                for k in ("origin", "carrier", "dep_sched", "event")
            )
            t_cut = dep - lead
            known = (origin >= 0) & (dep >= 0)
            groups = (origin, carrier_group(carrier, origin), origin)
            indexes = (self.o_dep, self.c_dep, self.o_arr)
            for kind, index, group in zip(NOWCAST_KINDS, indexes, groups, strict=True):
                rows = np.flatnonzero(known & (group >= 0))
                aggregates = _aggregate(index, group[rows], t_cut[rows], window, own[rows], audit)
                names = [name for name in NOWCAST_FEATURES if name.startswith(kind)]
                for name, values in zip(names, _window_features(kind, *aggregates), strict=True):
                    out[name][block][rows] = values
        return out


def nowcast_features(
    events: dict[str, np.ndarray],
    queries: dict[str, np.ndarray],
    lead: int,
    window: int,
    audit: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """NOWCAST_FEATURES of `queries` among `events` (layouts: NowcastIndex.features)."""
    return NowcastIndex(events).features(queries, lead, window, audit)


def _aggregate(
    index: EventIndex,
    group: np.ndarray,
    t_cut: np.ndarray,
    width: int,
    own: np.ndarray,
    audit: dict[str, int] | None,
) -> tuple[np.ndarray, ...]:
    """Per row: flights in its window, how many happened before t_cut, the sum and max of their
    delays, and the summed minutes from scheduled time to t_cut of the others."""
    lo, hi = index.window(group, t_cut, width)
    count = hi - lo
    n = len(t_cut)
    done, delay_sum, wait_sum = np.zeros(n), np.zeros(n), np.zeros(n)
    delay_max = np.full(n, -np.inf)
    ends = np.cumsum(count)
    start = 0
    while start < n:  # rows [start, stop) with at most MAX_PAIRS pairs, or a single row
        offset = int(ends[start - 1]) if start else 0
        stop = max(int(np.searchsorted(ends, offset + MAX_PAIRS, side="right")), start + 1)
        total = int(ends[stop - 1]) - offset
        if total:
            m, cnt = stop - start, count[start:stop]
            row = np.repeat(np.arange(m), cnt)
            first = np.cumsum(cnt) - cnt
            pos = np.repeat(lo[start:stop] - first, cnt) + np.arange(total)
            t = t_cut[start:stop][row]
            key = index.key[pos]
            sched = key & TIME_MASK
            delay = index.delay[pos]
            happened = index.happened(sched, delay, t)
            done[start:stop] = np.bincount(row, weights=happened, minlength=m)
            delay_sum[start:stop] = np.bincount(
                row, weights=np.where(happened, delay, 0.0), minlength=m
            )
            wait_sum[start:stop] = np.bincount(
                row, weights=np.where(happened, 0, t - sched), minlength=m
            )
            nonempty = cnt > 0
            delay_max[start:stop][nonempty] = np.maximum.reduceat(
                np.where(happened, delay, -np.inf), first[nonempty]
            )
            if audit is not None:
                audit["pairs"] += total
                audit["own_flight"] += int(
                    np.count_nonzero(index.event[pos] == own[start:stop][row])
                )
                audit["at_or_after_cutoff"] += int(np.count_nonzero(sched >= t))
                elsewhere = (key >> TIME_BITS) != group[start:stop][row]
                audit["outside_window"] += int(np.count_nonzero(elsewhere | (sched < t - width)))
        start = stop
    return count, done, delay_sum, delay_max, wait_sum


def _window_features(
    kind: str,
    count: np.ndarray,
    done: np.ndarray,
    delay_sum: np.ndarray,
    delay_max: np.ndarray,
    wait_sum: np.ndarray,
) -> list[np.ndarray]:
    """The features of one kind, in NOWCAST_FEATURES order (float64)."""
    n = count.astype(np.float64)
    pending = n - done
    with np.errstate(invalid="ignore", divide="ignore"):
        values = [
            n,
            pending,
            np.where(n > 0, pending / n, np.nan),
            np.where(done > 0, delay_sum / done, np.nan),
        ]
        if kind != "o_arr":
            values.append(np.where(done > 0, delay_max, np.nan))
            values.append(np.where(pending > 0, wait_sum / pending, np.nan))
    return values


def _rewrite_future(
    events: dict[str, np.ndarray], airport: int, t_cut: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """`events` with every outcome unknown at t_cut (on `airport`'s clock) drawn at random.

    Departures from (arrivals at) `airport` scheduled at or after t_cut get any outcome, even one
    before t_cut; those due before t_cut but not departed (arrived) by then are cancelled or
    happen at t_cut or later; the other end of each flight, at another airport, gets anything.
    Outcomes that happened before t_cut stay.
    """
    out = dict(events)
    for kind, side in (("dep", "origin"), ("arr", "dest")):
        sched = np.asarray(events[f"{kind}_sched"], np.float64)
        delay = np.array(events[f"{kind}_delay"], dtype=np.float64)
        here = np.asarray(events[side]) == airport
        n = len(delay)
        to_cut = t_cut - sched
        k = rng.integers(1, 601, n)
        options = np.stack([np.full(n, np.nan), to_cut, to_cut + k, to_cut - k])  # last: before
        pick = rng.integers(0, len(options), n)
        anything = options[pick, np.arange(n)]
        not_before = options[pick % 3, np.arange(n)]
        free = ~here | (sched >= t_cut)
        due = here & (sched < t_cut) & ~(sched + delay < t_cut)
        delay[free] = anything[free]
        delay[due] = not_before[due]
        out[f"{kind}_delay"] = delay
    return out


def _rewrite_past(
    events: dict[str, np.ndarray],
    airport: int,
    t_cut: int,
    window: int,
    kind: str,
    rng: np.random.Generator,
) -> dict[str, np.ndarray] | None:
    """`events` without the recorded outcome of one flight of the window that departed from
    (kind "dep") or arrived at ("arr") `airport` before t_cut; None if the window has none."""
    side = "origin" if kind == "dep" else "dest"
    sched = np.asarray(events[f"{kind}_sched"], np.float64)
    delay = np.array(events[f"{kind}_delay"], dtype=np.float64)
    in_window = (np.asarray(events[side]) == airport) & (sched >= t_cut - window) & (sched < t_cut)
    candidates = np.flatnonzero(in_window & (sched + delay < t_cut))
    if not len(candidates):
        return None
    delay[rng.choice(candidates)] = np.nan
    return {**events, f"{kind}_delay": delay}


def time_travel_check(
    events: dict[str, np.ndarray],
    index: NowcastIndex,
    queries: dict[str, np.ndarray],
    rows: np.ndarray,
    stored: np.ndarray,
    lead: int,
    window: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Check nowcast_time_travel (module docstring) on `rows` of the queries; its record.

    stored[i] holds the stored NOWCAST_FEATURES of query rows[i]. `index`, the NowcastIndex of
    `events`, only finds the flights at each row's airport: nowcast_features recomputes the
    features from scratch.
    """
    counts = dict.fromkeys(
        (
            "rows",
            "recomputed_differs",
            "future_rewritten_changed",
            "past_departure_removed_rows",
            "past_departure_removed_changed",
            "past_arrival_removed_rows",
            "past_arrival_removed_changed",
        ),
        0,
    )
    for r, values in zip(rows, stored, strict=True):
        airport, carrier, dep = (int(queries[k][r]) for k in ("origin", "carrier", "dep_sched"))
        if airport < 0 or dep < 0:
            continue
        t_cut = dep - lead
        start, stop = t_cut - window - DAY, dep + DAY
        near = np.union1d(
            index.o_dep.events(airport, start, stop), index.o_arr.events(airport, start, stop)
        )
        local = {name: column[near] for name, column in events.items()}
        query = {
            "origin": np.array([airport]),
            "carrier": np.array([carrier]),
            "dep_sched": np.array([dep]),
            "event": np.array([-1]),
        }
        future = _rewrite_future(local, airport, t_cut, rng)
        counts["rows"] += 1
        counts["recomputed_differs"] += not _same(local, query, values, lead, window)
        counts["future_rewritten_changed"] += not _same(future, query, values, lead, window)
        for kind, label in (("dep", "departure"), ("arr", "arrival")):
            past = _rewrite_past(local, airport, t_cut, window, kind, rng)
            if past is not None:
                counts[f"past_{label}_removed_rows"] += 1
                counts[f"past_{label}_removed_changed"] += not _same(
                    past, query, values, lead, window
                )
    ok = (
        counts["recomputed_differs"] == 0
        and counts["future_rewritten_changed"] == 0
        and all(
            0 < counts[f"past_{label}_removed_rows"] == counts[f"past_{label}_removed_changed"]
            for label in ("departure", "arrival")
        )
    )
    return {"passed": ok, **counts}


def _same(
    events: dict[str, np.ndarray],
    query: dict[str, np.ndarray],
    stored: np.ndarray,
    lead: int,
    window: int,
) -> bool:
    """Whether nowcast_features gives the single `query` exactly the `stored` values."""
    got = nowcast_features(events, query, lead, window)
    values = np.array([got[name][0] for name in NOWCAST_FEATURES], dtype=np.float32)
    return np.array_equal(values, stored, equal_nan=True)


def events_check(con: duckdb.DuckDBPyConnection, events: dict[str, np.ndarray]) -> dict[str, Any]:
    """Check nowcast_events_scanned (module docstring): `events` (in (is_test, pos) order, from
    _nowcast_events) against a plain read of the columns of table `featured` they come from;
    its record. Times and delays are read and compared one pair at a time."""
    order = "FROM featured ORDER BY is_test, pos"
    differing = {}
    for name in ("dep_sched", "arr_sched", "dep_delay", "arr_delay"):
        column = con.sql(f"SELECT nc_{name} {order}").to_arrow_table().column(0)
        if name.endswith("_sched"):  # missing: -1
            expected = pc.fill_null(column, -1).to_numpy().astype(np.int64)
        else:  # missing: NaN
            expected = column.to_numpy(zero_copy_only=False).astype(np.float32)
        del column
        differing[name] = _differing(np.asarray(events[name], expected.dtype), expected)
        del expected
    labels = con.sql(f"SELECT origin, dest, carrier {order}").to_arrow_table()
    airports = pa.chunked_array(
        labels["origin"].chunks + labels["dest"].chunks, type=labels.schema.field("origin").type
    )
    ids = {
        "airport": _names_one_to_one(np.concatenate([events["origin"], events["dest"]]), airports),
        "carrier": _names_one_to_one(events["carrier"], labels["carrier"]),
    }
    del labels, airports
    ok = not any(differing.values()) and all(ids.values())
    return {"passed": ok, "flights": len(events["origin"]), "differing": differing, "ids": ids}


def _differing(got: np.ndarray, expected: np.ndarray) -> int:
    """Positions where two arrays differ (NaN equals NaN); all of them if the lengths differ."""
    if len(got) != len(expected):
        return max(len(got), len(expected))
    same = got == expected
    if got.dtype.kind == "f":
        same |= np.isnan(got) & np.isnan(expected)
    return int(np.count_nonzero(~same))


def _names_one_to_one(ids: np.ndarray, labels: pa.ChunkedArray) -> bool:
    """Whether ids name labels one to one: the rows of a label share an id that no other label
    has, and the id is -1 exactly where the label is missing."""
    codes = pc.fill_null(pc.dictionary_encode(labels.combine_chunks()).indices, -1).to_numpy()
    if len(ids) != len(codes) or not np.array_equal(ids < 0, codes < 0):
        return False
    known = codes >= 0
    codes, ids = codes[known], np.asarray(ids)[known]
    if not len(codes):
        return True
    first = np.full(int(codes.max()) + 1, -1, dtype=np.int64)
    first[codes] = ids  # the id of one row of each label: then every row must agree with it
    return bool(np.array_equal(first[codes], ids) and np.unique(first).size == len(first))


def written_check(
    con: duckdb.DuckDBPyConnection,
    table: str,
    keys: dict[str, np.ndarray],
    n_rows: int,
    checked: np.ndarray,
) -> dict[str, Any]:
    """Check nowcast_rows_written (module docstring) on `table`, which should hold the n_rows
    rows once each; keys: is_test and pos of the sampled rows (in (is_test, pos) order) whose
    NOWCAST_FEATURES the time-travel check verified as `checked`. Its record."""
    joined, distinct = _one(
        con, f"SELECT count(*), count(DISTINCT 2 * pos + CAST(is_test AS BIGINT)) FROM {table}"
    )
    con.register("sampled", pa.table(keys))
    columns = ", ".join(NOWCAST_FEATURES)
    written = con.sql(
        f"SELECT {columns} FROM {table} SEMI JOIN sampled USING (is_test, pos) "
        "ORDER BY is_test, pos"
    ).to_arrow_table()
    con.unregister("sampled")
    values = np.empty((written.num_rows, len(NOWCAST_FEATURES)), dtype=np.float32)
    for j, name in enumerate(NOWCAST_FEATURES):
        values[:, j] = written[name].to_numpy(zero_copy_only=False)
    if values.shape == checked.shape:
        same = (values == checked) | (np.isnan(values) & np.isnan(checked))
        differ = int(np.count_nonzero(~same.all(axis=1)))
    else:  # a sampled row went missing (or came twice): none of them can be trusted
        differ = len(checked)
    ok = joined == distinct == n_rows and differ == 0
    return {
        "passed": ok,
        "rows": n_rows,
        "joined_rows": int(joined),
        "distinct_rows": int(distinct),
        "sampled_rows": len(checked),
        "sampled_differ": differ,
    }


# ---- checks ----------------------------------------------------------------------------------


def data_checks(
    con: duckdb.DuckDBPyConnection,
    table: str,
    categories: dict[str, list[str]],
    route_counts: str = "route_counts",
) -> dict[str, bool]:
    """Leakage checks on an encoded table (output columns plus is_test and route_label, the
    route's label); name -> passed.

    train_before_test      every train-pool date lies before every test date.
    train_only_statistics  every category occurs in the train pool, and route_freq equals the
                           number of train-period flights on the row's route as counted
                           separately in the table `route_counts` (route label, n); 0 for a
                           route without train-period flights.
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
        f"SELECT coalesce(bool_and(t.{ROUTE_FREQ} = coalesce(r.n, 0)), true) "
        f"FROM {table} t LEFT JOIN {route_counts} r ON r.route = t.route_label",
    )
    return {
        "train_before_test": bool(before),
        "train_only_statistics": bool(categories_ok and route_freq_ok),
    }


def passed(result: Any) -> bool:
    """Whether a leakage check result passed: a bool, or a record with a `passed` entry."""
    return bool(result.get("passed")) if isinstance(result, dict) else bool(result)


# ---- preparation -----------------------------------------------------------------------------


def prepare(params: dict, raw_dir: Path, out_dir: Path, name: str) -> DatasetMeta:
    """Build train_pool/test parquet, categories.json and meta.json from the monthly archives."""
    train_months, test_months = months(params["train_months"]), months(params["test_months"])
    if test_months[0] <= train_months[-1]:
        raise ValueError(f"test_months must start after train_months end: {params}")
    nowcast = nowcast_params(params)
    offending = source_check(nowcast is not None)
    checks: dict[str, Any] = {"features_known_before_departure": not offending}
    _require(checks, offending)  # before any data is read

    archives = {ym: archive_path(raw_dir, *ym) for ym in train_months + test_months}
    source_files = [_source_file(path, archive_url(*ym)) for ym, path in archives.items()]
    seed = int(params.get("sample_seed", 0))
    features = [*FEATURES, *(NOWCAST_FEATURES if nowcast else [])]
    columns = {**SOURCE_COLUMNS, **(NOWCAST_SOURCE_COLUMNS if nowcast else {})}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META_FILE).unlink(missing_ok=True)  # meta.json marks a finished preparation
    with (
        tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp-") as tmp,
        duckdb.connect(str(Path(tmp) / "bts.duckdb"), config=DUCKDB_CONFIG) as con,
    ):
        _load(con, archives, set(test_months), Path(tmp), columns)
        notes = _filter_periods(con, train_months, test_months)
        first_day = _add_features(con, nowcast is not None)
        events = _nowcast_events(con) if nowcast else None
        if events is not None:  # before anything is computed from them
            checks["nowcast_events_scanned"] = events_check(con, events[0])
            _require(checks)
        notes += _sample(con, params.get("max_train_pool_rows"), params.get("test_rows"), seed)
        if nowcast and events is not None:
            nowcast_checks, nowcast_notes = _add_nowcast(con, *events, *nowcast, seed, first_day)
            events = None  # frees the event arrays
            checks |= nowcast_checks
            notes += nowcast_notes
        categories = _encode(con, features)
        checks |= data_checks(con, "encoded", categories)
        _require(checks)
        _write(con, out_dir, features)
        summary = _summary(con, categories)

    meta = DatasetMeta(
        name=name,
        source=SOURCE,
        features=features,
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


def _require(checks: dict[str, Any], detail: Any = None) -> None:
    failed = {check: result for check, result in checks.items() if not passed(result)}
    if failed:
        shown = detail or {check: r for check, r in failed.items() if isinstance(r, dict)}
        raise LeakageError(
            f"Leakage checks failed: {list(failed)}" + (f" ({shown})" if shown else "")
        )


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
    columns: dict[str, str],
) -> None:
    """Read `columns` of every monthly CSV into the table `flights` (one month at a time)."""
    names = ", ".join(f"{col} {kind}" for col, kind in columns.items())
    types = "{" + ", ".join(f"'{col}': '{kind}'" for col, kind in columns.items()) + "}"
    con.execute(f"CREATE TABLE flights ({names}, is_test BOOLEAN)")
    for (year, month), path in sorted(archives.items()):
        [csv] = extract(path, tmp, members=[_csv_member(path)])
        (rows,) = _one(
            con,
            f"INSERT INTO flights SELECT {', '.join(columns)}, ? "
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


def _add_features(con: duckdb.DuckDBPyConnection, nowcast: bool) -> date:
    """Features, targets and the within-period position of every flight (table `featured`), the
    train-period flights per route (table `route_counts`, for data_checks), and with `nowcast`
    the timeline columns nc_*; returns the first loaded day."""
    first, last = _one(con, "SELECT min(FlightDate), max(FlightDate) FROM flights")
    dates = np.arange(np.datetime64(first, "D"), np.datetime64(last, "D") + np.timedelta64(1, "D"))
    holidays = pa.table({"FlightDate": dates, "holiday_days": days_to_nearest_holiday(dates)})
    con.register("holidays", holidays)
    numeric = ", ".join(f"CAST({sql} AS FLOAT) AS {col}" for col, sql in NUMERIC_SQL.items())
    labels = ", ".join(f"{sql} AS {col}" for col, sql in CATEGORICAL_SQL.items())
    timeline = ""
    if nowcast:
        epoch = (first - timedelta(days=NOWCAST_EPOCH_DAYS)).isoformat()
        timeline = "".join(
            f", {sql.format(epoch=epoch)} AS {col}"
            for col, sql in {**NOWCAST_SCHEDULE_SQL, **NOWCAST_OUTCOME_SQL}.items()
        )
    con.execute(
        f"CREATE TABLE route_counts AS SELECT {ROUTE_LABEL} AS route, count(*) AS n "
        f"FROM flights WHERE NOT is_test AND {ROUTE_LABEL} IS NOT NULL GROUP BY ALL"
    )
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
            {timeline}
        FROM flights LEFT JOIN holidays USING (FlightDate)
        """
    )
    con.unregister("holidays")
    con.execute("DROP TABLE flights")
    return first


def _nowcast_events(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, np.ndarray], int]:
    """Every loaded flight as a nowcast event (layout: NowcastIndex) in (is_test, pos) order,
    and the number of train-period flights: event i is train flight pos = i, or test flight
    pos = i - that number."""

    def ids(labels: str) -> str:
        return (
            "(SELECT label, CAST(row_number() OVER (ORDER BY label) - 1 AS INTEGER) AS id "
            f"FROM ({labels}) WHERE label IS NOT NULL)"
        )

    airports = ids("SELECT origin AS label FROM featured UNION SELECT dest FROM featured")
    carriers = ids("SELECT DISTINCT carrier AS label FROM featured")
    table = con.sql(
        f"""
        WITH airports AS {airports}, carriers AS {carriers}
        SELECT coalesce(o.id, -1) AS origin, coalesce(d.id, -1) AS dest,
            coalesce(c.id, -1) AS carrier,
            CAST(coalesce(f.nc_dep_sched, -1) AS INTEGER) AS dep_sched,
            CAST(coalesce(f.nc_arr_sched, -1) AS INTEGER) AS arr_sched,
            CAST(f.nc_dep_delay AS FLOAT) AS dep_delay, CAST(f.nc_arr_delay AS FLOAT) AS arr_delay
        FROM featured f
        LEFT JOIN airports o ON o.label = f.origin
        LEFT JOIN airports d ON d.label = f.dest
        LEFT JOIN carriers c ON c.label = f.carrier
        ORDER BY f.is_test, f.pos
        """
    ).to_arrow_table()
    events = {}
    for name in table.column_names:  # column by column, so the rows are never held twice
        column = table[name]
        table = table.drop_columns([name])
        if name.endswith("_delay"):
            column = pc.fill_null(column, np.float32("nan"))
        events[name] = column.to_numpy()
        del column
    (n_train,) = _one(con, "SELECT count(*) FILTER (WHERE NOT is_test) FROM featured")
    return events, n_train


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
    kept = [c for c in con.table("featured").columns if not c.startswith(NOWCAST_COLUMN_PREFIX)]
    con.register("picks", picks)
    con.execute(
        f"CREATE TABLE chosen AS SELECT {', '.join(kept)} "
        "FROM featured SEMI JOIN picks USING (is_test, pos)"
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


def _add_nowcast(
    con: duckdb.DuckDBPyConnection,
    events: dict[str, np.ndarray],
    n_train: int,
    lead: int,
    window: int,
    seed: int,
    first_day: date,
) -> tuple[dict[str, Any], list[str]]:
    """Add NOWCAST_FEATURES to the table `chosen`; returns their leakage checks and notes.

    The features are computed QUERY_BLOCK rows at a time into the table `nowcast`, so they are
    never all held in memory; `events` is emptied once they are done.
    """
    rows = con.sql("SELECT is_test, pos FROM chosen ORDER BY is_test, pos").to_arrow_table()
    is_test, pos = rows["is_test"].to_numpy(), rows["pos"].to_numpy()
    del rows
    event = pos + np.where(is_test, n_train, 0)
    queries = {"event": event, **{k: events[k][event] for k in ("origin", "carrier", "dep_sched")}}
    n, n_pool = len(event), int(np.count_nonzero(~is_test))
    rng = np.random.default_rng([seed, NOWCAST_CHECK_STREAM])
    picks = [
        rng.choice(n_pool, size=min(NOWCAST_CHECK_ROWS["pool"], n_pool), replace=False),
        n_pool
        + rng.choice(n - n_pool, size=min(NOWCAST_CHECK_ROWS["test"], n - n_pool), replace=False),
    ]
    sample = np.sort(np.concatenate(picks))
    stored = np.empty((len(sample), len(NOWCAST_FEATURES)), dtype=np.float32)
    empty = np.zeros((2, 2), dtype=np.int64)  # [departures, arrivals] x [pool, test]
    audit = dict.fromkeys(("pairs", "own_flight", "at_or_after_cutoff", "outside_window"), 0)
    index = NowcastIndex(events)
    columns = ", ".join(f"{name} FLOAT" for name in NOWCAST_FEATURES)
    con.execute(f"CREATE TABLE nowcast (is_test BOOLEAN, pos BIGINT, {columns})")
    for start in range(0, n, QUERY_BLOCK):
        block = slice(start, min(start + QUERY_BLOCK, n))
        features = index.features({k: v[block] for k, v in queries.items()}, lead, window, audit)
        inside = (sample >= block.start) & (sample < block.stop)
        for j, name in enumerate(NOWCAST_FEATURES):
            stored[inside, j] = features[name][sample[inside] - block.start]
        for i, name in enumerate(("o_dep_sched_n", "o_arr_sched_n")):
            zero = features[name] == 0
            empty[i] += [
                np.count_nonzero(zero & ~is_test[block]),
                np.count_nonzero(zero & is_test[block]),
            ]
        con.register("block", _block_table(is_test[block], pos[block], features))
        con.execute("INSERT INTO nowcast SELECT * FROM block")
        con.unregister("block")
        del features
    windows_ok = audit["own_flight"] == audit["at_or_after_cutoff"] == audit["outside_window"] == 0
    checks = {
        "nowcast_windows_before_cutoff": {"passed": windows_ok, "rows": n, **audit},
        "nowcast_time_travel": time_travel_check(
            events, index, queries, sample, stored, lead, window, rng
        ),
    }
    shares = empty / np.maximum([n_pool, n - n_pool], 1)
    notes = [
        f"Nowcast: features at t_cut = scheduled departure - {lead} min over the windows "
        f"[t_cut - {window} min, t_cut), counted over all {len(events['origin']):,} flights of "
        "the loaded months",
        "Nowcast windows without any flight (counts 0, means NaN): departures "
        f"{shares[0, 0]:.1%} of pool and {shares[0, 1]:.1%} of test rows, arrivals "
        f"{shares[1, 0]:.1%} and {shares[1, 1]:.1%}",
        *_nowcast_coverage(index, queries, is_test, n_train, lead, window, first_day),
    ]
    del index, queries
    events.clear()
    con.execute(
        "CREATE TABLE with_nowcast AS SELECT * FROM chosen JOIN nowcast USING (is_test, pos)"
    )
    keys = {"is_test": is_test[sample], "pos": pos[sample]}
    checks["nowcast_rows_written"] = written_check(con, "with_nowcast", keys, n, stored)
    con.execute("DROP TABLE chosen")
    con.execute("DROP TABLE nowcast")
    con.execute("ALTER TABLE with_nowcast RENAME TO chosen")
    return checks, notes


def _block_table(is_test: np.ndarray, pos: np.ndarray, features: dict[str, np.ndarray]) -> pa.Table:
    """One block of nowcast features with the keys (is_test, pos) of its rows."""
    return pa.table({"is_test": is_test, "pos": pos, **features})


def _nowcast_coverage(
    index: NowcastIndex,
    queries: dict[str, np.ndarray],
    is_test: np.ndarray,
    n_train: int,
    lead: int,
    window: int,
    first_day: date,
) -> list[str]:
    """Notes on windows cut short by the first loaded day, and on test-period flights in the
    windows of train rows (event ids from n_train on)."""
    day_one = NOWCAST_EPOCH_DAYS * DAY  # the first loaded day, 00:00 on every clock
    later = [  # test-period flights up to each index position
        np.concatenate([[0], np.cumsum(i.event >= n_train, dtype=np.int64)])
        for i in (index.o_dep, index.c_dep, index.o_arr)
    ]
    counts = np.zeros((3, 2), dtype=np.int64)  # before day one, on day one, sees test flights
    for start in range(0, len(is_test), QUERY_BLOCK):
        block = slice(start, min(start + QUERY_BLOCK, len(is_test)))
        origin, carrier, dep = (
            np.asarray(queries[k][block], np.int64) for k in ("origin", "carrier", "dep_sched")
        )
        test = is_test[block]
        begins = dep - lead - window
        early = (dep >= 0) & (begins < day_one)
        on_day_one = (begins >= day_one) & (begins < day_one + DAY)
        sees_test = np.zeros(len(dep), dtype=bool)
        groups = (origin, carrier_group(carrier, origin), origin)
        indexes = (index.o_dep, index.c_dep, index.o_arr)
        for event_index, group, cumulative in zip(indexes, groups, later, strict=True):
            lo, hi = event_index.window(group, dep - lead, window)
            sees_test |= (group >= 0) & (dep >= 0) & ~test & (cumulative[hi] > cumulative[lo])
        for row, mask in enumerate((early, on_day_one, sees_test)):
            counts[row] += [np.count_nonzero(mask & ~test), np.count_nonzero(mask & test)]
    return [
        f"Nowcast windows starting before the first loaded day {first_day} (earlier flights "
        f"missing): {counts[0, 0]:,} pool and {counts[0, 1]:,} test rows; starting on it "
        f"(arrivals of flights dated the day before missing): {counts[1, 0]:,} and "
        f"{counts[1, 1]:,}",
        f"Train rows whose nowcast windows hold flights dated in the test period: {counts[2, 0]:,}",
    ]


def _encode(con: duckdb.DuckDBPyConnection, features: list[str]) -> dict[str, list[str]]:
    """Codes of the sorted pool labels and ROW_IDs (table `encoded`); returns the labels."""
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
    numeric = [col for col in features if col not in CATEGORICAL_SQL]
    con.execute(
        f"""
        CREATE TABLE encoded AS
        SELECT
            CAST(row_number() OVER (ORDER BY c.is_test, c.pos) - 1 AS BIGINT) AS {ROW_ID},
            {", ".join(f"c.{col}" for col in numeric)},
            {", ".join(codes)},
            {", ".join(f"c.{col}" for col in TARGETS)},
            c.{TIME_COL},
            c.is_test,
            c.route AS route_label
        FROM chosen c
        {" ".join(joins)}
        """
    )
    con.execute("DROP TABLE chosen")
    return categories


def _write(con: duckdb.DuckDBPyConnection, out_dir: Path, features: list[str]) -> None:
    columns = ", ".join([ROW_ID, *features, *TARGETS, TIME_COL])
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
        + f", count(*) FILTER (WHERE {ROUTE_FREQ} = 0) FROM encoded WHERE is_test",
    )
    missing = _one(
        con, "SELECT " + ", ".join(f"count(*) - count({c})" for c in NUMERIC_SQL) + " FROM encoded"
    )
    summary["notes"] = [
        "Test rows whose label is missing or unseen in the pool (code -1): "
        + ", ".join(f"{c} {n:,}" for c, n in zip(categories, unseen[:-1], strict=True))
        + f"; on a route without train-period flights (route_freq 0): {unseen[-1]:,}",
        "Missing numeric feature values: "
        + (
            ", ".join(f"{c} {n:,}" for c, n in zip(NUMERIC_SQL, missing, strict=True) if n)
            or "none"
        ),
    ]
    return summary
