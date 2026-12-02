"""Dataset registry: download raw data and prepare it into the layout described in advent.schema."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ..config import ConfigError
from ..schema import (
    CATEGORIES_FILE,
    META_FILE,
    PROCESSED_DIR,
    RAW_DIR,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)

SOURCES: dict[str, str] = {
    "bts": "advent.data.bts",
    "backblaze": "advent.data.backblaze",
    "synthetic": "advent.data.synthetic",
}


def get_source(source: str) -> ModuleType:
    """Return the module that implements a data source.

    Every source module provides PREP_VERSION and two functions; `params` is the config's
    `dataset` section:

    PREP_VERSION: int
        Bumped whenever prepare writes different data for the same params. Stored in
        DatasetMeta.prep_version; a preparation with another version is rebuilt, and runs on it
        no longer count as done (DatasetMeta.version).
    download(params: dict, raw_dir: Path) -> list[Path]
        Fetch the raw files into raw_dir. Idempotent: existing files are verified, not refetched.
    prepare(params: dict, raw_dir: Path, out_dir: Path, name: str) -> DatasetMeta
        Build train_pool.parquet, test.parquet, categories.json and meta.json in out_dir (layout
        and column conventions: advent.schema), run the leakage checks (raise if one fails),
        store `params` verbatim in DatasetMeta.params and PREP_VERSION in
        DatasetMeta.prep_version, and return the DatasetMeta it wrote.
    """
    if source not in SOURCES:
        raise ConfigError(f"Unknown data source {source!r}; known: {sorted(SOURCES)}")
    return importlib.import_module(SOURCES[source])


def dataset_dir(name: str) -> Path:
    return PROCESSED_DIR / name


def same_params(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two dataset sections are equal as plain JSON, the way meta.json stores them."""

    def canonical(obj: dict[str, Any]) -> str:
        return json.dumps(json.loads(json.dumps(obj, default=str)), sort_keys=True)

    return canonical(a) == canonical(b)


def prepare_dataset(
    cfg: dict[str, Any], *, download: bool = True, force: bool = False
) -> DatasetMeta:
    """Download (optionally) and prepare the dataset of a config.

    An existing preparation is reused when it was built from identical parameters by the same
    PREP_VERSION of the source module, unless force=True.
    """
    name, params = cfg["name"], cfg["dataset"]
    source = get_source(params["source"])
    out_dir = dataset_dir(name)
    meta_path = out_dir / META_FILE
    if meta_path.exists() and not force:
        meta = DatasetMeta.load(meta_path)
        if not same_params(meta.params, params):
            print(f"[data] {name}: parameters changed since the last preparation, rebuilding")
        elif meta.prep_version != source.PREP_VERSION:
            print(
                f"[data] {name}: prepared by version {meta.prep_version} of the preparation code, "
                f"now {source.PREP_VERSION}; rebuilding"
            )
        else:
            print(f"[data] {name}: already prepared ({meta.train_pool_rows:,} pool rows)")
            return meta
    raw_dir = RAW_DIR / params["source"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    if download:
        source.download(params, raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return source.prepare(params, raw_dir, out_dir, name)


def load_meta(name: str) -> DatasetMeta:
    path = dataset_dir(name) / META_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset {name!r} is not prepared yet. Run: uv run advent data --config <its "
            "config> (or make data)"
        )
    return DatasetMeta.load(path)


def load_dataset(
    name: str, columns: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, DatasetMeta]:
    """Return (train_pool, test, meta).

    `columns` restricts the loaded columns; ROW_ID and the time/group/cluster columns are always
    included, and the test set always carries TEST_WEIGHT. Strings (such as serial numbers) load
    as categoricals and dates as datetime64, never as columns of Python objects.
    """
    meta = load_meta(name)
    directory = dataset_dir(name)
    keep = None
    if columns is not None:
        always = [ROW_ID, meta.time_col, meta.group_col, meta.cluster_col]
        keep = list(dict.fromkeys([c for c in always if c] + list(columns)))
    train = _read_parquet(directory / TRAIN_POOL_FILE, keep)
    test_columns = None if keep is None else list(dict.fromkeys([*keep, TEST_WEIGHT]))
    test = _read_parquet(directory / TEST_FILE, test_columns)
    return train, test, meta


def _read_parquet(path: Path, columns: list[str] | None) -> pd.DataFrame:
    """A parquet file as a DataFrame, converted column by column.

    Each Arrow column is freed once converted (split_blocks + self_destruct), so the data is
    never held twice: on a 10M-row Backblaze-like pool this took the memory footprint from
    3.5 GB (pd.read_parquet) to 2.1 GB.
    """
    return pq.read_table(path, columns=columns).to_pandas(
        strings_to_categorical=True, date_as_object=False, split_blocks=True, self_destruct=True
    )


def load_categories(name: str) -> dict[str, list[str]]:
    return json.loads((dataset_dir(name) / CATEGORIES_FILE).read_text())
