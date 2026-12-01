"""Download and extraction helpers shared by all data sources, and their LeakageError.

Every downloaded file is checked against configs/checksums/<source>.json (file name -> sha256).
New files are recorded on their first download, so later downloads on other machines are
verified against them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from ..schema import CHECKSUMS_DIR

USER_AGENT = "advent-tabpfn4/0.1 (reproducible research script)"
CHUNK = 1 << 20


class LeakageError(RuntimeError):
    """A leakage check failed. No meta.json is written, so the dataset never counts as prepared."""


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _checksum_file(group: str) -> Path:
    return CHECKSUMS_DIR / f"{group}.json"


def load_checksums(group: str) -> dict[str, str]:
    path = _checksum_file(group)
    return json.loads(path.read_text()) if path.exists() else {}


def record_checksum(group: str, name: str, digest: str) -> None:
    sums = load_checksums(group)
    sums[name] = digest
    path = _checksum_file(group)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(sums.items())), indent=2) + "\n")
    tmp.replace(path)


def verify_or_record(path: Path, group: str | None = None) -> str:
    """Check `path` against its recorded checksum, or record it if the file is new.

    The group defaults to the name of the file's directory (RAW_DIR/<source>/file -> <source>).
    Raises ValueError on a mismatch.
    """
    path = Path(path)
    group = group or path.parent.name
    digest = sha256_file(path)
    known = load_checksums(group).get(path.name)
    if known is None:
        record_checksum(group, path.name, digest)
        print(
            f"[checksum] WARNING: {path.name} had no recorded checksum, so it was not verified. "
            f"Its sha256 is now in {_checksum_file(group)}: commit that file so that other "
            "machines verify their download against it."
        )
    elif known != digest:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {known}, got {digest}. Delete the file and "
            f"download it again, or update {_checksum_file(group)} if the source changed."
        )
    return digest


def download(
    url: str,
    dest: Path,
    *,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    timeout: float = 60.0,
    verify: bool = True,
) -> Path:
    """Download `url` to `dest` unless it already exists, then verify or record its checksum.

    Writes to `<dest>.part` first and renames on success, so an interrupted download never
    leaves a truncated file behind.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_name(dest.name + ".part")
        request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
        for attempt in range(1, retries + 1):
            try:
                response = requests.get(url, stream=True, timeout=timeout, headers=request_headers)
                with response:
                    response.raise_for_status()
                    total = int(response.headers.get("content-length") or 0) or None
                    bar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, leave=False)
                    with part.open("wb") as out, bar:
                        for block in response.iter_content(chunk_size=CHUNK):
                            out.write(block)
                            bar.update(len(block))
                part.replace(dest)
                break
            except (requests.RequestException, OSError) as err:
                part.unlink(missing_ok=True)
                if attempt == retries:
                    raise RuntimeError(f"Download failed after {retries} attempts: {url}") from err
                time.sleep(2**attempt)
    if verify:
        verify_or_record(dest)
    return dest


def extract(zip_path: Path, out_dir: Path, members: list[str] | None = None) -> list[Path]:
    """Extract all (or the named) members of a zip archive into out_dir.

    Members that already exist with the right size are skipped. Paths that would escape out_dir
    are rejected.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if members is not None:
            wanted = set(members)
            infos = [info for info in infos if info.filename in wanted]
        for info in infos:
            target = (out_dir / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe path in archive {zip_path}: {info.filename}")
            if not (target.exists() and target.stat().st_size == info.file_size):
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            extracted.append(target)
    return extracted
