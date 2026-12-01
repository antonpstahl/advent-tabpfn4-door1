"""Tests for advent.data.backblaze on a tiny synthetic quarter archive (offline)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import requests

from advent.data import backblaze, common
from advent.data.backblaze import LeakageError, Params, check_leakage
from advent.schema import CATEGORIES_FILE, META_FILE, ROW_ID, TEST_FILE, TEST_WEIGHT, DatasetMeta

DAYS = [date(2026, 1, 1) + timedelta(days=i) for i in range(20)]
SERIALS = [f"S{i:02d}" for i in range(16)]
# With test_serial_fraction 0.5 the documented md5 rule puts these serials into the test set.
TEST_SERIALS = {"S01", "S04", "S05", "S06", "S07", "S09", "S11", "S14"}
MODELS = {
    "S00": "ST4000DM000",
    "S02": "HGST HMS5C4040BLE640",
    "S03": "TOSHIBA MG07ACA14TA",
    "S08": "WDC WUH721816ALE6L4",
    "S10": "WUH721816ALE6L4",
    "S12": "CT250MX500SSD1",
    "S13": "ST4000DM000",
    "S15": "ST12000NM0008",
    "S01": "ST4000DM000",
    "S04": "TOSHIBA MG07ACA14TA",
    "S05": "NEWMODEL X",  # unseen in the train pool
    "S06": "WDC WUH721816ALE6L4",
    "S07": "ST12000NM0008",
    "S09": "HGST HMS5C4040BLE640",
    "S11": "ST4000DM000",
    "S14": "ST4000DM000",
}
FAILS = {
    "S00": date(2026, 1, 6),  # train, inside the train window
    "S02": date(2026, 1, 10),  # train, in the gap after the train window
    "S04": date(2026, 1, 14),  # test, inside the test window
    "S07": date(2026, 1, 16),  # test, last test day
    "S01": date(2026, 1, 17),  # test, after the test window
}
RETIRED = {"S03": date(2026, 1, 7)}  # leaves the data without a failure row
ABSENT = {("S03", date(2026, 1, 2))}  # no row that day
NEW_COLUMNS_FROM = date(2026, 1, 7)  # datacenter and smart_187_raw appear on this day
BASE_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
EARLY_COLUMNS = [*BASE_COLUMNS, "smart_5_raw", "smart_9_raw", "smart_197_raw"]
LATE_COLUMNS = [
    *BASE_COLUMNS,
    "datacenter",
    "smart_197_raw",
    "smart_187_raw",
    "smart_5_normalized",
    "smart_5_raw",
    "smart_9_raw",
]
DUPLICATE = ("S13", date(2026, 1, 5))  # appears twice that day; the second row is dropped


def drive_rows(day: date) -> list[dict[str, object]]:
    rows = []
    for i, serial in enumerate(SERIALS):
        end = FAILS.get(serial) or RETIRED.get(serial)
        if (end is not None and day > end) or (serial, day) in ABSENT:
            continue
        k = (day - DAYS[0]).days
        row = {
            "date": day.isoformat(),
            "serial_number": serial,
            "model": MODELS[serial],
            "capacity_bytes": -1 if serial == "S15" else 4_000_787_030_016,
            "failure": int(FAILS.get(serial) == day),
            "smart_5_raw": (i + 1) * k,
            "smart_9_raw": 24 * (100 + k),
            "smart_197_raw": i,
        }
        if day >= NEW_COLUMNS_FROM:
            datacenter = "dc9" if serial == "S06" else f"dc{i % 2}"
            row |= {"datacenter": datacenter, "smart_187_raw": 1, "smart_5_normalized": 100}
        rows.append(row)
        if (serial, day) == DUPLICATE:
            rows.append(row | {"smart_197_raw": 777})
    return rows


def csv_text(day: date) -> str:
    columns = LATE_COLUMNS if day >= NEW_COLUMNS_FROM else EARLY_COLUMNS
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(drive_rows(day))
    return buffer.getvalue()


def write_archive(raw_dir: Path, days: list[date]) -> Path:
    """A quarter archive laid out like the real 2026 ones: folder, directory entry, junk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "data_Q1_2026.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data_Q1_2026/", "")
        archive.writestr("__MACOSX/data_Q1_2026/._2026-01-01.csv", "not a csv")
        for day in days:
            archive.writestr(f"data_Q1_2026/{day.isoformat()}.csv", csv_text(day))
    return path


def params(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "source": "backblaze",
        "quarters": ["2026Q1"],
        "train_window": {"start": "2026-01-03", "end": "2026-01-08"},
        "test_window": {"start": "2026-01-13", "end": "2026-01-16"},
        "horizon_days": 3,
        "test_serial_fraction": 0.5,
        "test_negatives": 1000,
        "smart_attributes": [5, 187, 197, 999],
        "smart_deltas": {"days": 2, "attributes": [5]},
        "min_coverage": 0.5,
        "sample_seed": 0,
    }
    return base | overrides


@dataclass
class Prepared:
    meta: DatasetMeta
    pool: pd.DataFrame
    test: pd.DataFrame
    categories: dict[str, list[str]]
    out_dir: Path


def prepare_into(root: Path, days: list[date] = DAYS, **overrides: object) -> Prepared:
    """Write the archive under root, prepare it into root/out; checksums stay under root."""
    raw_dir, out_dir = root / "raw" / "backblaze", root / "out"
    if not (raw_dir / "data_Q1_2026.zip").exists():
        write_archive(raw_dir, days)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(common, "CHECKSUMS_DIR", root / "checksums")
        meta = backblaze.prepare(params(**overrides), raw_dir, out_dir, "bb_test")
    return Prepared(
        meta=meta,
        pool=pd.read_parquet(out_dir / "train_pool.parquet"),
        test=pd.read_parquet(out_dir / TEST_FILE),
        categories=json.loads((out_dir / CATEGORIES_FILE).read_text()),
        out_dir=out_dir,
    )


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Prepared:
    return prepare_into(tmp_path_factory.mktemp("backblaze"))


def rows_of(frame: pd.DataFrame, serial: str) -> pd.DataFrame:
    return frame[frame["serial_number"] == serial].set_index("date")


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


# ---------------------------------------------------------------------------------------------
def test_layout_and_dtypes(prepared: Prepared) -> None:
    meta, pool, test = prepared.meta, prepared.pool, prepared.test
    assert meta.features == [
        "model",
        "manufacturer",
        "datacenter",
        "capacity_tb",
        "age_days",
        "smart_5_raw",
        "smart_197_raw",
        "smart_5_delta_2d",
    ]
    assert meta.categorical == ["model", "manufacturer", "datacenter"]
    assert meta.targets == {"fails_within_3d": "classification"}
    assert meta.time_col == "date"
    assert meta.group_col == meta.cluster_col == "serial_number"
    assert list(pool.columns) == [
        ROW_ID,
        "date",
        "serial_number",
        *meta.features,
        "fails_within_3d",
    ]
    assert list(test.columns) == [*pool.columns, TEST_WEIGHT]
    assert pool[ROW_ID].tolist() == list(range(len(pool)))
    assert test[ROW_ID].tolist() == list(range(len(pool), len(pool) + len(test)))
    assert (meta.train_pool_rows, meta.test_rows) == (len(pool), len(test))
    for frame in (pool, test):
        assert pd.api.types.is_datetime64_any_dtype(frame["date"])
        assert frame.sort_values(["date", "serial_number"]).index.tolist() == frame.index.tolist()
        assert frame["fails_within_3d"].dtype == np.int8
        for column in meta.features:
            expected = np.int32 if column in meta.categorical else np.float32
            assert frame[column].dtype == expected, column
    assert test[TEST_WEIGHT].dtype == np.float32
    assert meta.train_period == ["2026-01-03", "2026-01-08"]
    assert meta.test_period == ["2026-01-13", "2026-01-16"]
    assert DatasetMeta.load(prepared.out_dir / META_FILE) == meta
    assert meta.params == params()
    assert meta.source_files[0]["path"] == "backblaze/data_Q1_2026.zip"


def test_split_by_serial_hash_is_disjoint_and_stable(prepared: Prepared) -> None:
    def is_test(serial: str) -> bool:
        digest = hashlib.md5(f"{backblaze.SPLIT_SALT}:{serial}".encode()).hexdigest()
        return int(digest[:15], 16) / 16**15 < 0.5

    pool_serials, test_serials = (
        set(prepared.pool["serial_number"]),
        set(prepared.test["serial_number"]),
    )
    assert not pool_serials & test_serials
    assert {s for s in SERIALS if is_test(s)} == TEST_SERIALS  # pinned: same split forever
    assert pool_serials == set(SERIALS) - TEST_SERIALS
    assert test_serials == TEST_SERIALS
    assert prepared.meta.leakage_checks["serials_disjoint"] == {"passed": True, "shared_serials": 0}


def test_labels_include_failure_day_and_look_horizon_ahead(prepared: Prepared) -> None:
    pool, test = prepared.pool, prepared.test
    label = "fails_within_3d"
    assert rows_of(pool, "S00")[label].tolist() == [0, 1, 1, 1]  # fails 2026-01-06
    s02 = rows_of(pool, "S02")[label]  # fails 2026-01-10, after the train window
    assert s02.loc[day("2026-01-08")] == 1 and s02.drop(day("2026-01-08")).eq(0).all()
    assert rows_of(pool, "S03")[label].eq(0).all()  # retired without a failure: negative
    assert rows_of(test, "S04")[label].tolist() == [1, 1]
    assert rows_of(test, "S01")[label].tolist() == [0, 0, 1, 1]
    assert rows_of(test, "S07")[label].tolist() == [0, 1, 1, 1]
    assert "failure" not in pool.columns


def test_censoring_drops_every_row_whose_label_window_is_cut_off(tmp_path: Path) -> None:
    """Positive or not: keeping only the late rows with an observed failure would select on the
    outcome (every surviving late row a positive)."""
    prepared = prepare_into(tmp_path, days=DAYS[:16])  # data ends 2026-01-16, labels need -18
    test = prepared.test
    assert test["date"].max() == day("2026-01-14")  # 01-15 and 01-16 are censored
    assert rows_of(test, "S07")["fails_within_3d"].tolist() == [0, 1]  # its failure is observed
    notes = "\n".join(prepared.meta.notes)
    assert "train pool 0, test 14" in notes  # 7 drives x 2 days, S07 included
    assert "missing days: ['2026-01-17', '2026-01-18']" in notes


def test_deltas_come_from_the_row_exactly_k_days_earlier(prepared: Prepared) -> None:
    pool = prepared.pool
    s08 = rows_of(pool, "S08")  # smart_5_raw = 9 * day index, so every 2-day delta is 18
    assert s08["smart_5_delta_2d"].eq(18).all()
    s03 = rows_of(pool, "S03")["smart_5_delta_2d"]  # no row on 2026-01-02
    assert s03.loc[day("2026-01-03")] == 8  # reference 2026-01-01 lies before the window
    assert np.isnan(s03.loc[day("2026-01-04")])
    assert s03.drop(day("2026-01-04")).eq(8).all()
    assert prepared.meta.leakage_checks["deltas_past_only"]["rows_with_non_past_reference"] == 0


def test_features_and_repeated_rows(prepared: Prepared) -> None:
    pool = prepared.pool
    s13 = rows_of(pool, "S13")
    assert len(s13) == 6 and s13["smart_197_raw"].eq(13).all()  # the repeated row was dropped
    assert rows_of(pool, "S00")["age_days"].tolist() == [102, 103, 104, 105]
    assert np.allclose(rows_of(pool, "S00")["capacity_tb"], 4.000787)
    assert rows_of(pool, "S15")["capacity_tb"].isna().all()  # capacity_bytes = -1
    assert "Repeated (serial_number, date) rows removed: 1" in prepared.meta.notes


def test_low_coverage_and_absent_smart_features_are_dropped(prepared: Prepared) -> None:
    meta = prepared.meta
    assert "smart_187_raw" not in meta.features and "smart_999_raw" not in meta.features
    notes = "\n".join(meta.notes)
    assert "SMART columns absent from all files (all NULL): ['smart_999_raw']" in notes
    assert (
        "dropped (non-null in < 0.5 of train-pool rows): ['smart_187_raw', 'smart_999_raw']"
        in notes
    )
    assert f"smart_187_raw {13 / 45:.3f}" in notes  # 13 of the 45 train-pool rows have it


def test_categorical_codes_are_built_on_the_train_pool(prepared: Prepared) -> None:
    categories, pool, test = prepared.categories, prepared.pool, prepared.test
    assert categories["model"] == sorted({MODELS[s] for s in SERIALS if s not in TEST_SERIALS})
    assert categories["manufacturer"] == [
        "Crucial",
        "HGST",
        "Seagate",
        "Toshiba",
        "Western Digital",
    ]
    assert categories["datacenter"] == ["dc0", "dc1"]
    for serial in ("S10", "S12"):
        rows = rows_of(pool, serial)
        assert categories["model"][rows["model"].iloc[0]] == MODELS[serial]
    assert categories["manufacturer"][rows_of(pool, "S10")["manufacturer"].iloc[0]] == (
        "Western Digital"
    )
    assert rows_of(test, "S05")[["model", "manufacturer"]].eq(-1).all().all()  # unseen
    assert rows_of(test, "S06")["datacenter"].eq(-1).all()  # dc9 is unseen
    assert rows_of(pool, "S08")["datacenter"].loc[day("2026-01-03")] == -1  # column missing


def test_test_negatives_are_subsampled_with_inverse_weights(tmp_path: Path) -> None:
    full = prepare_into(tmp_path / "full")
    small = prepare_into(tmp_path / "small", test_negatives=5)
    y = "fails_within_3d"
    positives = full.test[full.test[y] == 1]
    n_negatives = int((full.test[y] == 0).sum())
    assert full.test[TEST_WEIGHT].eq(1).all()
    assert (
        small.test[small.test[y] == 1]
        .drop(columns=ROW_ID)
        .reset_index(drop=True)
        .equals(positives.drop(columns=ROW_ID).reset_index(drop=True))
    )
    negatives = small.test[small.test[y] == 0]
    assert len(negatives) == 5
    assert np.allclose(negatives[TEST_WEIGHT], n_negatives / 5)
    weighted = (small.test[y] * small.test[TEST_WEIGHT]).sum() / small.test[TEST_WEIGHT].sum()
    expected = len(positives) / (len(positives) + n_negatives)
    assert weighted == pytest.approx(expected, rel=1e-6)
    assert small.meta.positive_rate[y]["test_weighted"] == pytest.approx(expected, rel=1e-6)
    assert small.meta.positive_rate[y]["train_pool"] == pytest.approx(full.pool[y].mean())
    again = prepare_into(tmp_path / "small", test_negatives=5)  # same seed: same sample
    pd.testing.assert_frame_equal(again.test, small.test)


def test_output_is_deterministic(prepared: Prepared, tmp_path: Path) -> None:
    again = prepare_into(tmp_path)
    pd.testing.assert_frame_equal(again.pool, prepared.pool)
    pd.testing.assert_frame_equal(again.test, prepared.test)
    assert again.categories == prepared.categories
    assert again.meta.notes == prepared.meta.notes


def test_time_gap_is_enforced_before_reading(tmp_path: Path) -> None:
    with pytest.raises(LeakageError, match="horizon_days"):
        backblaze.prepare(
            params(test_window={"start": "2026-01-11", "end": "2026-01-16"}),
            tmp_path / "raw",
            tmp_path / "out",
            "bb_test",
        )


def test_check_leakage_raises_on_each_violation(tmp_path: Path) -> None:
    p = Params.parse(params())

    def frame(serials: list[str], day_text: str) -> pd.DataFrame:
        return pd.DataFrame(
            {"date": pd.to_datetime([day_text] * len(serials)), "serial_number": serials}
        )

    def run(pool: pd.DataFrame, test: pd.DataFrame, features: list[str], past: int) -> None:
        pool.to_parquet(tmp_path / "pool.parquet")
        test.to_parquet(tmp_path / "test.parquet")
        with duckdb.connect() as con:
            check_leakage(
                con, tmp_path / "pool.parquet", tmp_path / "test.parquet", features, p, past
            )

    clean = frame(["A", "B"], "2026-01-08"), frame(["C"], "2026-01-13")
    run(*clean, ["smart_5_raw"], 0)
    with pytest.raises(LeakageError, match="serials_disjoint"):
        run(clean[0], frame(["B"], "2026-01-13"), ["smart_5_raw"], 0)
    with pytest.raises(LeakageError, match="time_gap"):
        run(clean[0], frame(["C"], "2026-01-11"), ["smart_5_raw"], 0)
    with pytest.raises(LeakageError, match="no_label_features"):
        run(*clean, ["smart_5_raw", "failure"], 0)
    with pytest.raises(LeakageError, match="no_label_features"):
        run(*clean, ["fails_within_3d"], 0)
    with pytest.raises(LeakageError, match="deltas_past_only"):
        run(*clean, ["smart_5_raw"], 1)


def test_params_validation() -> None:
    with pytest.raises(ValueError, match="add \\['2025Q4'\\]"):
        Params.parse(params(train_window={"start": "2026-01-01", "end": "2026-01-08"}))
    with pytest.raises(ValueError, match="quarters must look like"):
        Params.parse(params(quarters=["2026-Q1"]))
    with pytest.raises(ValueError, match="missing key 'min_coverage'"):
        Params.parse({k: v for k, v in params().items() if k != "min_coverage"})


def test_member_day_handles_both_archive_layouts() -> None:
    assert backblaze._member_day("2026-07-01.csv") == date(2026, 7, 1)
    assert backblaze._member_day("data_Q2_2026/2026-05-20.csv") == date(2026, 5, 20)
    assert backblaze._member_day("__MACOSX/data_Q2_2026/._2026-05-20.csv") is None
    assert backblaze._member_day("data_Q2_2026/") is None


def test_download_fetches_each_configured_quarter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, Path]] = []
    monkeypatch.setattr(backblaze, "fetch", lambda url, dest: calls.append((url, dest)) or dest)
    paths = backblaze.download(params(quarters=["2025Q4", "2026Q1"]), tmp_path)
    base = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"
    assert calls == [
        (f"{base}/data_Q4_2025.zip", tmp_path / "data_Q4_2025.zip"),
        (f"{base}/data_Q1_2026.zip", tmp_path / "data_Q1_2026.zip"),
    ]
    assert paths == [dest for _, dest in calls]


@pytest.mark.network
def test_archive_url_responds() -> None:
    response = requests.head(
        backblaze.archive_url("2026Q3"),
        timeout=30,
        allow_redirects=True,
        headers={"User-Agent": common.USER_AGENT},
    )
    assert response.status_code == 200
    assert int(response.headers["Content-Length"]) > 100_000_000
