import mmap
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from advent import hardware
from advent.hardware import PeakMemory, git_commit, hardware_info, package_versions


def test_hardware_info_keys_and_types():
    info = hardware_info()
    assert set(info) == {"cpu", "gpu", "ram_gb", "os", "python"}
    assert all(isinstance(info[key], str) and info[key] for key in ("cpu", "gpu", "os", "python"))
    assert isinstance(info["ram_gb"], float) and info["ram_gb"] > 0
    assert re.search(r"\(\d+ cores", info["cpu"])


def test_package_versions_lists_installed_distributions_only():
    versions = package_versions(("numpy", "surely-not-an-installed-package"))
    assert set(versions) == {"numpy"}
    assert versions["numpy"] == np.__version__


def test_peak_memory_sees_a_short_lived_allocation():
    with PeakMemory(interval=0.01) as baseline:
        time.sleep(0.1)
    with PeakMemory(interval=0.01) as measured:
        block = np.ones(200 * 2**20 // 8)  # 200 MiB, written, so resident
        time.sleep(0.2)
        del block  # freed before the block ends: only the sampling thread can see it
    assert measured.peak_rss_gb - baseline.peak_rss_gb > 0.15
    assert measured.peak_vram_gb is None  # torch is not loaded
    assert not measured._thread.is_alive()


def test_peak_memory_reports_what_the_block_added():
    size = 200 * 2**20
    with PeakMemory(interval=0.01) as measured:
        # fresh pages straight from the system: memory that malloc kept from earlier tests
        # would be reused without adding to the process
        block = mmap.mmap(-1, size)
        block.write(b"\x01" * size)  # written, so resident
        time.sleep(0.2)
        block.close()
    assert measured.mem_start_gb > 0 and measured.peak_rss_gb > 0
    assert measured.mem_peak_gb - measured.mem_start_gb > 0.15  # the run's own share


@pytest.mark.skipif(sys.platform != "darwin", reason="the physical footprint is macOS only")
def test_the_physical_footprint_is_read_on_macos():
    footprint = hardware._phys_footprint(os.getpid())
    assert isinstance(footprint, int) and footprint > 10 * 2**20  # this Python process
    assert hardware._phys_footprint(2**30) is None  # no such process


def test_the_physical_footprint_elsewhere_falls_back_to_none(monkeypatch):
    monkeypatch.setattr(hardware.sys, "platform", "linux")
    assert hardware._phys_footprint(os.getpid()) is None  # PeakMemory then uses the RSS


git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo, *args: str) -> None:
    config = ["user.name=test", "user.email=test@example.org", "core.hooksPath=/dev/null"]
    subprocess.run(
        ["git", *(arg for item in config for arg in ("-c", item)), *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "ROOT", tmp_path)
    return tmp_path


def test_git_commit_without_repository(repo):
    assert git_commit() == "nogit"


@git
def test_git_commit_before_and_after_the_first_commit(repo):
    _git(repo, "init", "-q")
    (repo / "code.py").write_text("x = 1\n")
    assert git_commit() == "nogit"
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-q", "--no-gpg-sign", "-m", "first")
    head = git_commit()
    assert re.fullmatch(r"[0-9a-f]{4,40}", head)

    (repo / "results").mkdir()
    (repo / "results" / "runs.csv").write_text("run_id\n")
    (repo / "README.md").write_text("results table\n")
    assert git_commit() == head  # pipeline outputs do not make the code dirty

    (repo / "notes.txt").write_text("untracked\n")
    assert git_commit() == f"{head}-dirty"
    (repo / "notes.txt").unlink()
    (repo / "code.py").write_text("x = 2\n")
    assert git_commit() == f"{head}-dirty"
