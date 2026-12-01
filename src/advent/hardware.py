"""Hardware and environment capture, peak-memory measurement.

hardware_info() -> dict with keys
    cpu (str), gpu (str: "none"; Apple GPUs as "<chip> GPU (MPS)"; NVIDIA names via nvidia-smi),
    ram_gb (float), os (str), python (str)
package_versions(names=DEFAULT_PACKAGES) -> dict[str, str]   installed distributions only
git_commit() -> str   short hash, "-dirty" suffix with uncommitted changes, "nogit" otherwise
PeakMemory(interval=0.1): context manager. A daemon thread samples the RSS of this process and
    its children; after exit, .peak_rss_gb (float) and .peak_vram_gb (float | None, from
    torch.cuda.max_memory_allocated when torch with CUDA is importable).
"""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import psutil

from .schema import ROOT

DEFAULT_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "catboost",
    "duckdb",
    "pyarrow",
    "tabpfn",
    "tabpfn-client",
    "torch",
)
# Written by the pipeline itself (runs.csv, figures, the README results block). Changes there
# do not make the code differ from the commit, so they do not count as "dirty".
PIPELINE_OUTPUTS = ("results", "README.md")
GIB = 1024**3


def hardware_info() -> dict[str, Any]:
    """CPU (with core count), GPU, total RAM, operating system and Python version."""
    cpu = _cpu_name()
    return {
        "cpu": _with_core_count(cpu),
        "gpu": _gpu_name(cpu),
        "ram_gb": round(psutil.virtual_memory().total / GIB, 1),
        "os": _os_name(),
        "python": platform.python_version(),
    }


def package_versions(names: tuple[str, ...] = DEFAULT_PACKAGES) -> dict[str, str]:
    """Versions of the installed distributions among `names`; missing ones are left out."""
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def git_commit() -> str:
    """Short hash of HEAD, with "-dirty" if files outside PIPELINE_OUTPUTS differ from it.

    Untracked files count as changes. "nogit" without git, outside a repository, or before the
    first commit.
    """
    head = _run("git", "rev-parse", "--short", "HEAD", cwd=ROOT)
    if not head:
        return "nogit"
    excluded = [f":(exclude){path}" for path in PIPELINE_OUTPUTS]
    changes = _run("git", "status", "--porcelain", "--", ".", *excluded, cwd=ROOT)
    return f"{head}-dirty" if changes else head


class PeakMemory:
    """Peak memory of a block: `with PeakMemory() as mem: ...`, then mem.peak_rss_gb.

    A daemon thread adds up the resident set size of this process and its children every
    `interval` seconds, plus once on entry and once on exit; shorter spikes can be missed.
    peak_vram_gb is torch's peak allocated CUDA memory over all devices if torch has been
    imported (by the measured code or before) and sees a GPU, else None. PeakMemory never
    imports torch itself, which would add its own memory to the measurement.
    """

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.peak_rss_gb = 0.0
        self.peak_vram_gb: float | None = None
        self._process = psutil.Process()
        self._peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> PeakMemory:
        cuda = _torch_cuda()
        if cuda is not None:
            for device in range(cuda.device_count()):
                cuda.reset_peak_memory_stats(device)
        self._peak_bytes = self._rss()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, name="PeakMemory", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._peak_bytes = max(self._peak_bytes, self._rss())
        self.peak_rss_gb = self._peak_bytes / GIB
        cuda = _torch_cuda()
        if cuda is not None:
            devices = range(cuda.device_count())
            self.peak_vram_gb = sum(cuda.max_memory_allocated(d) for d in devices) / GIB

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self._peak_bytes = max(self._peak_bytes, self._rss())

    def _rss(self) -> int:
        total = self._process.memory_info().rss
        for child in self._process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:  # the child exited or is not ours to inspect
                continue
        return total


def _run(*command: str, cwd: Path | None = None) -> str | None:
    """Stripped stdout of a command, or None if it is missing, fails or hangs."""
    try:
        result = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _cpu_name() -> str:
    system = platform.system()
    if system == "Darwin":
        name = _run("sysctl", "-n", "machdep.cpu.brand_string")
    elif system == "Linux":
        name = _linux_cpu_name()
    else:
        name = platform.processor()
    return name or platform.machine() or "unknown CPU"


def _linux_cpu_name() -> str | None:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    return None


def _with_core_count(cpu: str) -> str:
    cores = psutil.cpu_count(logical=False)
    threads = psutil.cpu_count(logical=True)
    if not cores:
        return cpu
    if threads and threads != cores:
        return f"{cpu} ({cores} cores, {threads} threads)"
    return f"{cpu} ({cores} cores)"


def _gpu_name(cpu: str) -> str:
    if shutil.which("nvidia-smi"):
        listing = _run(
            "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"
        )
        if listing:
            gpus = Counter(_nvidia_gpu(line) for line in listing.splitlines())
            return ", ".join(gpu if k == 1 else f"{k}x {gpu}" for gpu, k in gpus.items())
    if platform.system() == "Darwin" and cpu.startswith("Apple"):
        return f"{cpu} GPU (MPS)"
    return "none"


def _nvidia_gpu(line: str) -> str:
    """'NVIDIA A100-SXM4-80GB, 81920' (MiB) -> 'NVIDIA A100-SXM4-80GB (80 GB)'."""
    name, _, mib = line.rpartition(",")
    try:
        return f"{name.strip()} ({float(mib) / 1024:.0f} GB)"
    except ValueError:
        return line.strip()


def _os_name() -> str:
    system, machine = platform.system(), platform.machine()
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]} ({machine})"
    if system == "Linux":
        try:
            name = platform.freedesktop_os_release()["PRETTY_NAME"]
        except (OSError, KeyError):
            name = f"Linux {platform.release()}"
        return f"{name} ({machine})"
    return platform.platform()


def _torch_cuda() -> ModuleType | None:
    """torch.cuda if torch is already imported and sees a GPU, else None."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return torch.cuda
