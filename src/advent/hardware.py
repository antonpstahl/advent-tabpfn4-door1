"""Hardware and environment capture, peak-memory measurement.

hardware_info() -> dict with keys
    cpu (str), gpu (str: "none"; Apple GPUs as "<chip> GPU (MPS)"; NVIDIA names via nvidia-smi),
    ram_gb (float), os (str), python (str)
package_versions(names=DEFAULT_PACKAGES) -> dict[str, str]   installed distributions only
git_commit() -> str   short hash, "-dirty" suffix with uncommitted changes, "nogit" otherwise
PeakMemory(interval=0.1): context manager. A daemon thread samples the memory of this process and
    its children; after exit, .peak_rss_gb (float: resident set size), .mem_start_gb and
    .mem_peak_gb (float: the physical footprint on macOS, else the RSS, at entry and at the
    peak) and .peak_vram_gb (float | None, from torch.cuda.max_memory_allocated when torch
    with CUDA is importable).
    On macOS the footprint is the measure to report: pages the system compresses under memory
    pressure leave the RSS but still count there, so RSS understates use and differs between
    identical runs. mem_peak_gb - mem_start_gb is what the measured block added (a lower
    bound: memory that earlier work freed and the allocator kept is reused unseen).
"""

from __future__ import annotations

import contextlib
import ctypes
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
    """Peak memory of a block: `with PeakMemory() as mem: ...`, then mem.mem_peak_gb.

    A daemon thread adds up the memory of this process and its children every `interval`
    seconds, plus once on entry and once on exit; shorter spikes can be missed. Two measures:
    the resident set size (peak_rss_gb) and the physical footprint on macOS, else the RSS
    (mem_start_gb at entry, mem_peak_gb at the peak; see the module docstring).
    peak_vram_gb is torch's peak allocated CUDA memory over all devices if torch has been
    imported (by the measured code or before) and sees a GPU, else None. PeakMemory never
    imports torch itself, which would add its own memory to the measurement.
    """

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.peak_rss_gb = 0.0
        self.mem_start_gb = 0.0
        self.mem_peak_gb = 0.0
        self.peak_vram_gb: float | None = None
        self._process = psutil.Process()
        self._peak_rss = 0
        self._peak_mem = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> PeakMemory:
        cuda = _torch_cuda()
        if cuda is not None:
            for device in range(cuda.device_count()):
                cuda.reset_peak_memory_stats(device)
        self._peak_rss, start = self._usage()
        self._peak_mem = start
        self.mem_start_gb = start / GIB
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, name="PeakMemory", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._record(*self._usage())
        self.peak_rss_gb = self._peak_rss / GIB
        self.mem_peak_gb = self._peak_mem / GIB
        cuda = _torch_cuda()
        if cuda is not None:
            devices = range(cuda.device_count())
            self.peak_vram_gb = sum(cuda.max_memory_allocated(d) for d in devices) / GIB

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self._record(*self._usage())

    def _record(self, rss: int, mem: int) -> None:
        self._peak_rss = max(self._peak_rss, rss)
        self._peak_mem = max(self._peak_mem, mem)

    def _usage(self) -> tuple[int, int]:
        """(RSS, memory) in bytes of this process and its children; memory as in the docstring."""
        processes = [self._process]
        with contextlib.suppress(psutil.Error):
            processes += self._process.children(recursive=True)
        rss = mem = 0
        for process in processes:
            try:
                resident = process.memory_info().rss
            except psutil.Error:  # the child exited or is not ours to inspect
                continue
            rss += resident
            footprint = _phys_footprint(process.pid)
            mem += resident if footprint is None else footprint
        return rss, mem


class _RusageInfoV4(ctypes.Structure):
    """struct rusage_info_v4 of <sys/resource.h> (macOS), as proc_pid_rusage fills it."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (f"ri_{name}", ctypes.c_uint64)
        for name in [
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
            "cpu_time_qos_default",
            "cpu_time_qos_maintenance",
            "cpu_time_qos_background",
            "cpu_time_qos_utility",
            "cpu_time_qos_legacy",
            "cpu_time_qos_user_initiated",
            "cpu_time_qos_user_interactive",
            "billed_system_time",
            "serviced_system_time",
            "logical_writes",
            "lifetime_max_phys_footprint",
            "instructions",
            "cycles",
            "billed_energy",
            "serviced_energy",
            "interval_max_phys_footprint",
            "runnable_time",
        ]
    ]


RUSAGE_INFO_V4 = 4
_LIBSYSTEM: list[Any] = []  # the loaded libSystem, once tried ([None] if it cannot be loaded)


def _phys_footprint(pid: int) -> int | None:
    """The physical footprint in bytes of a process on macOS (proc_pid_rusage), else None."""
    if sys.platform != "darwin":
        return None
    if not _LIBSYSTEM:
        try:
            _LIBSYSTEM.append(ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True))
        except OSError:
            _LIBSYSTEM.append(None)
    library = _LIBSYSTEM[0]
    if library is None:
        return None
    info = _RusageInfoV4()
    if library.proc_pid_rusage(int(pid), RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return int(info.ri_phys_footprint)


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
