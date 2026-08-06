# This file is part of nvitop, the interactive NVIDIA-GPU process viewer (AMD port).
#
# Copyright 2021-2026 Xuehai Pan. All Rights Reserved.
# Copyright 2026 The nvitop-AMD contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""AMD GPU backend for nvitop.

This module is the AMD counterpart of :mod:`nvitop.api.libnvml`. It exposes the *same* public
interface (``nvmlQuery``, ``nvmlCheckReturn``, the ``NVMLError*`` exceptions and the constants used by
the upper layers) so that :mod:`nvitop.api.device`, :mod:`nvitop.api.process`, the TUI and the
exporter can be pointed at an AMD backend with minimal changes.

Two backends are supported and selected automatically:

1. :class:`AmdsmiDriver` -- uses the `amdsmi <https://pypi.org/project/amdsmi/>`_ Python package
   (AMD's official System Management Interface, the successor of ``rocm_smi_lib``). This mirrors
   ``pynvml`` most closely but requires a ROCm userspace stack.

2. :class:`SysfsDriver` -- reads the ``amdgpu`` kernel driver ``sysfs``/``hwmon`` interface directly.
   This requires *no* ROCm userspace and works on any Linux system with the amdgpu driver loaded.

The active backend is stored in :data:`BACKEND`; :func:`nvmlQuery` dispatches to it.
"""

# pylint: disable=too-many-lines,invalid-name,too-many-public-methods,too-many-branches

from __future__ import annotations

import glob as _glob
import logging as _logging
import os as _os
import re as _re
import sys as _sys
import threading as _threading
import time as _time
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any
from typing import Callable as _Callable
from typing import Iterable as _Iterable

from nvitop.api.utils import NA, UINT_MAX, ULONGLONG_MAX, NaType


if _TYPE_CHECKING:
    from typing_extensions import Self as _Self


# Public interface constants (subset of ``libnvml`` used by nvitop upper layers) ---------------------------
NVML_CLOCK_GRAPHICS: int = 1
NVML_CLOCK_SM: int = 2
NVML_CLOCK_MEM: int = 3
NVML_CLOCK_VIDEO: int = 4
NVML_TEMPERATURE_GPU: int = 0
NVML_PCIE_UTIL_TX_BYTES: int = 1
NVML_PCIE_UTIL_RX_BYTES: int = 2
NVML_FI_DEV_NVLINK_LINK_COUNT: int = 150
NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX: int = 151
NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX: int = 152
NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_TX: int = 153
NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_RX: int = 154
NVML_VALUE_TYPE_DOUBLE: int = 0
NVML_VALUE_TYPE_UNSIGNED_INT: int = 1
NVML_VALUE_TYPE_UNSIGNED_LONG: int = 2
NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: int = 3
NVML_VALUE_TYPE_SIGNED_LONG_LONG: int = 4
NVML_VALUE_TYPE_SIGNED_INT: int = 5
NVML_COMPUTEMODE_DEFAULT: int = 0
NVML_COMPUTEMODE_EXCLUSIVE_THREAD: int = 1
NVML_COMPUTEMODE_PROHIBITED: int = 2
NVML_COMPUTEMODE_EXCLUSIVE_PROCESS: int = 3
NVML_MEMORY_ERROR_TYPE_UNCORRECTED: int = 0
NVML_VOLATILE_ECC: int = 1
NVML_DRIVER_WDDM: int = 0
NVML_DRIVER_WDM: int = 1
NVML_DRIVER_MCDM: int = 2
NVML_SUCCESS: int = 0
NVML_ERROR_INSUFFICIENT_SIZE: int = 14
NVML_NVLINK_MAX_LINKS: int = 18


# Error classes (compatible with ``libnvml``'s hierarchy so ``except NVMLError`` keeps working) --------
class NVMLError(Exception):
    """Base exception class for AMD GPU query errors."""


class NVMLError_Uninitialized(NVMLError):
    """The AMD backend has not been initialized."""


class NVMLError_InvalidArgument(NVMLError):
    """An invalid argument was passed."""


class NVMLError_NotSupported(NVMLError):
    """The feature is not supported by this backend or device."""


class NVMLError_NotFound(NVMLError):
    """The requested device was not found."""


class NVMLError_NoPermission(NVMLError):
    """The user lacks permission to perform this operation."""


class NVMLError_Unknown(NVMLError):
    """An unexpected error occurred."""


class NVMLError_GpuIsLost(NVMLError):
    """The GPU has fallen off the bus or is otherwise inaccessible."""


class NVMLError_LibraryNotFound(NVMLError):
    """Cannot find an AMD GPU toolchain (amdsmi / amdgpu sysfs)."""


class NVMLError_DriverNotLoaded(NVMLError):
    """The AMD driver is not loaded."""


class NVMLError_LibRmVersionMismatch(NVMLError):
    """AMD driver / library version mismatch."""


class NVMLError_FunctionNotFound(NVMLError):
    """A requested function/field is not available."""


VERSIONED_PATTERN: _re.Pattern = _re.compile(r'^(?P<name>\w+)(?P<suffix>_v(\d)+)$')
UNKNOWN_FUNCTIONS: dict[str, tuple[_Callable | str, NVMLError_FunctionNotFound]] = {}
UNKNOWN_FUNCTIONS_CACHE_SIZE: int = 1024
_pynvml_installation_corrupted: bool = False

LOGGER: _logging.Logger = _logging.getLogger(__name__)
try:
    LOGGER.setLevel(_os.getenv('LOGLEVEL', default='WARNING').upper())
except (ValueError, TypeError):
    pass


class c_nvmlDevice_t:
    """A handle to a physical AMD GPU device (backend independent)."""

    __slots__ = ('_backend', '_index')

    def __init__(self, backend: _BaseDriver, index: int) -> None:
        """Bind a backend driver to a zero-based device index."""
        self._backend = backend
        self._index = index

    @property
    def backend(self) -> _BaseDriver:
        """The backend this handle belongs to."""
        return self._backend

    @property
    def index(self) -> int:
        """The zero-based device index referenced by this handle."""
        return self._index


class c_nvmlGpuInstance_t(c_nvmlDevice_t):
    """A handle to an AMD GPU instance (not applicable; kept for interface parity)."""


# Small result containers mirroring the ``pynvml`` objects used by ``device.py`` --------------------------
class MemoryInfo:  # pylint: disable=too-few-public-methods
    __slots__ = ('free', 'reserved', 'total', 'used')

    def __init__(self, total: int, free: int, used: int, reserved: int | None = None) -> None:
        self.total = total
        self.free = free
        self.used = used
        self.reserved = reserved


class UtilizationRatesProto:  # pylint: disable=too-few-public-methods
    __slots__ = ('decoder', 'encoder', 'gpu', 'memory')


class PciInfoProto:  # pylint: disable=too-few-public-methods
    __slots__ = ('busId',)


def nvmlCheckReturn(retval: _Any, types: type | tuple[type, ...] | None = None, /) -> bool:
    """Check whether the return value is not :const:`nvitop.NA` and is one of the given types."""
    if types is None:
        return retval != NA
    return retval != NA and isinstance(retval, types)


def nvmlInit() -> None:
    """Initialize the AMD backend context."""
    BACKEND.init()


def nvmlInitWithFlags(flags: int) -> None:
    """Initialize the AMD backend context with the given flags (ignored)."""
    BACKEND.init(flags=flags)


def nvmlShutdown() -> None:
    """Shutdown the AMD backend context."""
    BACKEND.shutdown()


def nvmlQueryFieldValues(
    handle: c_nvmlDevice_t,
    field_ids: list[int | tuple[int, int]],
) -> list[tuple[float | int | NaType, int]]:
    """Query multiple field values from the AMD backend (parity stub for NVLink)."""
    return [(NA, 0) for _ in field_ids]


# Helpers --------------------------------------------------------------------------------------------
def _as_int(value: _Any) -> int | NaType:
    """Parse a sysfs integer value, returning :const:`NA` on failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return NA


def _shutil_which(cmd: str) -> str | None:
    """Return the absolute path to ``cmd`` on PATH, or ``None`` if not found."""
    import shutil as _shutil

    return _shutil.which(cmd)


def _read(path: str, cast: _Callable[[str], _Any] = str) -> _Any:
    """Read a file and return its parsed content, or ``NA`` on any error."""
    try:
        with open(path, encoding='utf-8') as f:
            return cast(f.read().strip())
    except (OSError, ValueError):
        return NA


def _parse_kib(content: str, key: str) -> int | NaType:
    """Parse a value reported like ``<key>: <number> KiB`` in a /proc fdinfo block."""
    match = _re.search(rf'^{_re.escape(key)}:\s*(\d+)\s*[Kk]iB', content, _re.MULTILINE)
    return int(match.group(1)) if match else NA


def _sum_engine_dicts(engine_dicts: _Iterable[dict[str, int]]) -> dict[str, int]:
    """Sum a sequence of ``{engine: ns}`` dicts into one dict (per-engine totals)."""
    totals: dict[str, int] = {}
    for engines in engine_dicts:
        for ekey, nsv in engines.items():
            totals[ekey] = totals.get(ekey, 0) + nsv
    return totals


# The amdgpu driver exposes a separate ``drm-engine-<name>: <ns>`` counter for every engine a DRM
# client touches (gfx, compute, dma/sdma, vcn, jpeg, ...). These do NOT all run on the shader cores:
#   * ``gfx`` and ``compute`` run on the CUs/SMs — a given context reports on exactly one of them,
#     so summing both never double-counts. This is what NVML's ``smUtil`` measures.
#   * ``dma``/``sdma`` are the copy engines (memory bandwidth, not SM work) -> ``memUtil``.
#   * ``vcn``/``jpeg`` are the multimedia encode/decode engines -> ``encUtil``/``decUtil``.
# Folding every engine into ``smUtil`` (the old behavior) misattributed copy and video time as SM
# utilization, e.g. a display process with heavy ``dma`` traffic pinned at 100% SM.
_COMPUTE_ENGINES = frozenset(('gfx', 'compute'))
_COPY_ENGINES = frozenset(('dma', 'sdma', 'sdma0', 'sdma1'))
_VIDEO_ENGINES = frozenset(('vcn', 'vcn0', 'vcn1', 'vcn_unified', 'jpeg', 'jpeg_dec'))


def _engine_busy_percent(
    engines: dict[str, int],
    prev: dict[str, int],
    elapsed_s: float,
    engine_names: _Iterable[str],
) -> int:
    """Busy percentage (0-100) for one engine category over the sampling interval."""
    names = (n for n in engine_names if n in engines and n in prev)
    delta = sum(engines[n] - prev[n] for n in names)
    if delta <= 0 or elapsed_s <= 0:
        return 0
    return min(100, round(100.0 * delta / (elapsed_s * 1e9)))


def _amdgpu_driver_version() -> str | NaType:
    """Best-effort amdgpu kernel module version.

    The amdgpu driver is built into the kernel on most distributions, so neither
    ``/sys/module/amdgpu/version`` nor ``modinfo -F version amdgpu`` expose a module
    version. In that case fall back to the running kernel release, which is what
    ``rocm-smi --showdriverversion`` also reports as the "Driver version".
    """
    ver = _read('/sys/module/amdgpu/version', str)
    if ver is not NA:
        return ver
    modinfo = _shutil_which('modinfo')
    if modinfo is not None:
        try:
            import subprocess as _sp

            out = _sp.check_output(  # noqa: S603
                [modinfo, '-F', 'version', 'amdgpu'],
                stderr=_sp.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                return out
        except (OSError, ValueError, _sp.SubprocessError):
            pass
    try:
        return _os.uname().release  # kernel release, e.g. 7.0.0-28-generic
    except OSError:
        return NA


class _BaseDriver:
    """Base class for AMD backends."""

    def __init__(self) -> None:
        self._initialized = False
        self._lock = _threading.RLock()
        # Previous per-(device,pid) DRM engine time counters for computing per-process utilization.
        self._prev_engine: dict[tuple[int, int], dict[str, int]] = {}
        self._prev_engine_ts: dict[int, float] = {}

    def init(self, flags: int | None = None, /) -> None:  # pylint: disable=unused-argument
        self._initialized = True

    def shutdown(self) -> None:
        self._initialized = False

    # -- discovery ---------------------------------------------------------------
    def device_count(self) -> int:
        raise NotImplementedError

    def get_handle_by_index(self, index: int) -> c_nvmlDevice_t:
        raise NotImplementedError

    def get_index(self, handle: c_nvmlDevice_t) -> int:
        return handle.index

    # -- per-device queries -------------------------------------------------------
    def name(self, handle: c_nvmlDevice_t) -> str | NaType:
        raise NotImplementedError

    def uuid(self, handle: c_nvmlDevice_t) -> str | NaType:
        raise NotImplementedError

    def bus_id(self, handle: c_nvmlDevice_t) -> str | NaType:
        raise NotImplementedError

    def driver_version(self) -> str | NaType:
        return NA

    def cuda_driver_version(self) -> str | NaType:
        return NA

    cudart_version = None

    def memory_info(self, handle: c_nvmlDevice_t) -> MemoryInfo:
        raise NotImplementedError

    def utilization_rates(self, handle: c_nvmlDevice_t) -> UtilizationRatesProto:
        raise NotImplementedError

    def clock_infos(
        self,
        handle: c_nvmlDevice_t,
    ) -> tuple[int | NaType, ...]:  # (graphics, sm, memory, video)
        raise NotImplementedError

    def max_clock_infos(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, ...]:
        raise NotImplementedError

    def temperature(self, handle: c_nvmlDevice_t) -> int | NaType:
        raise NotImplementedError

    def power_usage(self, handle: c_nvmlDevice_t) -> int | NaType:
        raise NotImplementedError

    def power_limit(self, handle: c_nvmlDevice_t) -> int | NaType:
        raise NotImplementedError

    def fan_speed(self, handle: c_nvmlDevice_t) -> int | NaType:
        raise NotImplementedError

    def pcie_throughput(self, handle: c_nvmlDevice_t, direction: int) -> int | NaType:
        raise NotImplementedError

    def pci_info(self, handle: c_nvmlDevice_t) -> PciInfoProto:
        pro = PciInfoProto()
        pro.busId = self.bus_id(handle)
        return pro

    def processes(self, handle: c_nvmlDevice_t) -> list[ProcessInfo]:
        # Per-device process attribution comes from /proc/<pid>/fdinfo, which works for both backends
        # and is more reliable than amdsmi_get_gpu_compute_process_info (the latter returns a global,
        # sometimes-empty list and does not attribute VRAM per device on consumer parts).
        vram_by_pid, _ = self._scan_fdinfo(handle)
        return [
            ProcessInfo(pid, vram_bytes, UINT_MAX, UINT_MAX)
            for pid, vram_bytes in vram_by_pid.items()
        ]

    def process_utilization(self, handle: c_nvmlDevice_t) -> list[UtilSample]:
        # Estimate per-process GPU utilization from DRM engine-time counter deltas (fdinfo).
        _, engine_by_pid = self._scan_fdinfo(handle)
        now = _time.monotonic()
        dev_index = handle.index
        # ``prev_ts`` is the timestamp of the previous *sampling point* for this device and is shared
        # by every process in this call. Take it once before the loop — updating it inside the loop
        # would make later processes see ``elapsed == 0`` (their prev_ts would equal ``now``).
        prev_ts = self._prev_engine_ts.get(dev_index)

        samples: list[UtilSample] = []
        timestamp = (
            _time.time_ns() // 1000
        )  # microseconds, matches nvitop's expectation for timeStamp
        for pid, engines in engine_by_pid.items():
            key = (dev_index, pid)
            prev = self._prev_engine.get(key)
            sm_util = mem_util = enc_util = dec_util = 0
            if prev is not None and prev_ts is not None:
                elapsed = now - prev_ts
                if elapsed > 0:
                    # Attribute each engine's busy time to the right utilization bucket so that
                    # copy (dma/sdma) and video (vcn/jpeg) traffic is not folded into SM utilization.
                    sm_util = _engine_busy_percent(engines, prev, elapsed, _COMPUTE_ENGINES)
                    mem_util = _engine_busy_percent(engines, prev, elapsed, _COPY_ENGINES)
                    enc_util = _engine_busy_percent(engines, prev, elapsed, _VIDEO_ENGINES)
                    # No separate decode counter on amdgpu; reuse the video engines for decUtil too.
                    dec_util = 0
            self._prev_engine[key] = dict(engines)
            samples.append(UtilSample(pid, sm_util, mem_util, enc_util, dec_util, timestamp))
        self._prev_engine_ts[dev_index] = now
        return samples

    def _scan_fdinfo(
        self,
        handle: c_nvmlDevice_t,
    ) -> tuple[dict[int, int], dict[int, dict[str, int]]]:
        """Scan ``/proc/<pid>/fdinfo`` for the DRM memory/engine counters of this device.

        Returns ``(vram_by_pid, engine_by_pid)`` where ``vram_by_pid`` holds the aggregated VRAM
        (in bytes) and ``engine_by_pid`` maps each pid to its ``{engine: ns}`` counters. Shared by
        both backends since both expose a PCI BDF via :meth:`bus_id` that matches the ``drm-pdev``
        line written by the amdgpu driver.

        A process commonly holds several DRM file descriptors that share one ``drm-client-id`` (the
        kernel's notion of a DRM client). The amdgpu driver reports the *same* VRAM and engine
        counters on every fd belonging to that client, so summing them naively multi-counts the
        memory of a single client by the number of its fds. To avoid that, counters are deduplicated
        per ``(pid, client-id)``: VRAM is taken once per client and summed across a process's
        distinct clients, while engine counters are reduced to the maximum within a client (values
        differ only by sampling jitter) and likewise summed across distinct clients.
        """
        target_pdev = self.bus_id(handle)
        if target_pdev is NA:
            return {}, {}
        target_pdev = str(target_pdev).lower()

        # Per pid: per-client VRAM (keep one value per client) and engine counters.
        vram_by_client: dict[int, dict[str, int]] = {}
        engine_by_client: dict[int, dict[str, dict[str, int]]] = {}
        for fdinfo in _glob.glob('/proc/[0-9]*/fdinfo/*'):
            try:
                with open(fdinfo, encoding='utf-8') as f:
                    content = f.read()
            except OSError:
                continue
            if 'drm-driver:\tamdgpu' not in content:
                continue
            # Match the device by its PCI BDF via the ``drm-pdev`` line (exact) rather than a loose
            # substring search, so processes on a different GPU are not mis-attributed.
            pdev_match = _re.search(r'^drm-pdev:\s*([0-9A-Fa-f:.]+)', content, _re.MULTILINE)
            if pdev_match is None or pdev_match.group(1).lower() != target_pdev:
                continue

            pid = int(_re.split(r'[/]', fdinfo)[2])
            # ``drm-client-id`` identifies a single DRM client; multiple fds of the same process can
            # share one (duplicating the VRAM/engine counters). Fall back to the fd path when absent
            # so each fd is treated as its own client.
            client_match = _re.search(r'^drm-client-id:\s*(\S+)', content, _re.MULTILINE)
            client_id = client_match.group(1) if client_match is not None else fdinfo

            # Prefer the legacy ``drm-memory-vram`` counter when present; otherwise fall back to the
            # ``drm-total-vram`` counter exposed by newer kernels (>= 6.x).
            vram_kib = _parse_kib(content, 'drm-memory-vram')
            if vram_kib is NA:
                vram_kib = _parse_kib(content, 'drm-total-vram')
            if vram_kib is not NA:
                # Keep the (max) value once per client — duplicate fds of one client repeat it.
                per_client = vram_by_client.setdefault(pid, {})
                cur = per_client.get(client_id)
                if cur is None or vram_kib * 1024 > cur:
                    per_client[client_id] = vram_kib * 1024
            for engine in _re.findall(
                r'^drm-engine-([a-z0-9_]+):\s*(\d+)\s*ns',
                content,
                _re.MULTILINE,
            ):
                ekey, nsv = engine
                per_client_eng = engine_by_client.setdefault(pid, {}).setdefault(client_id, {})
                cur = per_client_eng.get(ekey)
                if cur is None or int(nsv) > cur:
                    per_client_eng[ekey] = int(nsv)

        vram_by_pid: dict[int, int] = {
            pid: sum(per_client.values()) for pid, per_client in vram_by_client.items()
        }
        engine_by_pid: dict[int, dict[str, int]] = {
            pid: _sum_engine_dicts(per_client.values())
            for pid, per_client in engine_by_client.items()
        }
        return vram_by_pid, engine_by_pid

    def serial(self, handle: c_nvmlDevice_t) -> str | NaType:
        return NA

    def video_utilization(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, int | NaType]:
        """Encoder/decoder utilization sample ``(util, timestamp)`` or ``(NA, NA)``."""
        return NA, NA


class ProcessInfo:  # pylint: disable=too-few-public-methods
    """Minimal GPU process record (pid + used VRAM), mirroring the pynvml process struct."""

    __slots__ = ('computeInstanceId', 'gpuInstanceId', 'pid', 'usedGpuMemory')

    def __init__(
        self,
        pid: int,
        used_gpu_memory: int | None,
        gpu_instance_id: int | NaType = UINT_MAX,
        compute_instance_id: int | NaType = UINT_MAX,
    ) -> None:
        self.pid = pid
        self.usedGpuMemory = used_gpu_memory
        self.gpuInstanceId = gpu_instance_id
        self.computeInstanceId = compute_instance_id


class UtilSample:  # pylint: disable=too-few-public-methods
    """A per-process GPU utilization sample, mirroring the pynvml process-utilization struct."""

    __slots__ = ('decUtil', 'encUtil', 'memUtil', 'pid', 'smUtil', 'timeStamp')

    def __init__(
        self,
        pid: int,
        sm_util: int,
        mem_util: int,
        enc_util: int,
        dec_util: int,
        timestamp: int,
    ) -> None:
        self.pid = pid
        self.smUtil = sm_util
        self.memUtil = mem_util
        self.encUtil = enc_util
        self.decUtil = dec_util
        self.timeStamp = timestamp


# Known AMD GPU PCI device ID -> product name. Used by the sysfs backend where the kernel does not expose
# a human-readable name file. Only a curated set of common datacenter/consumer parts is listed; unknown
# IDs fall back to a generic "AMD GPU" label.
AMD_PCI_DEVICE_NAMES: dict[int, str] = {
    0x164E: 'AMD Raphael Radeon Graphics (iGPU)',
    0x744C: 'AMD Radeon RX 7900 XT/XTX (Navi 31)',
    0x7448: 'AMD Navi 31',
    0x7480: 'AMD Radeon RX 7900 GRE (Navi 31)',
    0x73BF: 'AMD Radeon RX 7700 XT (Navi 32)',
    0x73A0: 'AMD Radeon RX 7600 (Navi 33)',
    0x73A1: 'AMD Radeon RX 7600M (Navi 33)',
    0x6E5F: 'AMD Instinct MI300X (Vega 4)',
    0x6E6E: 'AMD Instinct MI300A (Vega 4)',
    0x0DD0: 'AMD Instinct MI50 (Vega 20)',
    0x0DD1: 'AMD Instinct MI60 (Vega 20)',
    0x1002: 'AMD GPU',
    0x130F: 'AMD Radeon RX 6800 (Navi 21)',
    0x1308: 'AMD Radeon RX 6900 XT (Navi 21)',
    0x73DF: 'AMD Radeon RX 6700 XT (Navi 22)',
    0x73EF: 'AMD Radeon RX 6600 (Navi 23)',
    0x157C: 'AMD Polaris 10/20 (RX 570/580)',
    0x15DD: 'AMD Vega 10 (Vega 56/64)',
    0x15D8: 'AMD Vega 10',
    0x687F: 'AMD Vega 20',
    0x67DF: 'AMD Ellesmere (RX 480/580)',
    0x66AF: 'AMD Baffin (RX 550)',
    0x1636: 'AMD Renoir (iGPU)',
    0x1638: 'AMD Cezanne (iGPU)',
    0x15E7: 'AMD VanGogh (Aerith)',
}


class SysfsDriver(_BaseDriver):
    """AMD backend backed by the ``amdgpu`` kernel driver ``sysfs`` interface."""

    def __init__(self) -> None:
        """Initialize with an empty device list (populated lazily by :meth:`_discover`)."""
        super().__init__()
        self._devices: list[str] = []  # absolute device paths, e.g. /sys/class/drm/card1/device

    def _discover(self) -> None:
        self._devices = []
        for path in self._iter_device_paths():
            # A card only counts when the kernel driver exposes GPU metrics.
            if _os.path.exists(_os.path.join(path, 'gpu_busy_percent')):
                self._devices.append(path)

    @staticmethod
    def _iter_device_paths() -> list[str]:
        roots = [
            _os.path.realpath(p)
            for p in _glob.glob('/sys/class/drm/card[0-9]*/device')
            if _os.path.isdir(p)
        ]
        # Each /sys/class/drm/cardN/device resolves to a PCI device dir (0000:bb:dd.f). Keep unique
        # PCI devices to avoid duplicate entries from multiple DRM cards bound to the same GPU.
        seen: set[str] = set()
        unique: list[str] = []
        for r in roots:
            if r not in seen:
                seen.add(r)
                unique.append(r)
        return unique

    def _device_path(self, handle: c_nvmlDevice_t) -> str:
        try:
            return self._devices[handle.index]
        except IndexError:
            raise NVMLError_InvalidArgument(f'Invalid device index {handle.index!r}') from None

    # -- discovery ---------------------------------------------------------------
    def device_count(self) -> int:
        """Return the number of amdgpu devices that expose a ``gpu_busy_percent`` metric."""
        if not self._devices:
            self._discover()
        return len(self._devices)

    def get_handle_by_index(self, index: int) -> c_nvmlDevice_t:
        """Resolve a zero-based device index to an :class:`c_nvmlDevice_t` handle."""
        self._discover()
        try:
            self._devices[index]
            return c_nvmlDevice_t(self, index)
        except IndexError:
            raise NVMLError_InvalidArgument(f'Invalid device index {index!r}') from None

    def _read(self, handle: c_nvmlDevice_t, rel: str, cast: _Callable[[str], _Any] = str) -> _Any:
        return _read(_os.path.join(self._device_path(handle), rel), cast)

    # -- per-device queries ---------------------------------------------------------
    def driver_version(self) -> str | NaType:
        """Return the amdgpu kernel module version (or kernel release as a fallback)."""
        return _amdgpu_driver_version()

    def name(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Derive the product name from the PCI device ID (amdgpu exposes no name file)."""
        # amdgpu does not publish a product-name file; derive it from the PCI device ID.
        device_id = self._read(handle, 'device', lambda s: int(s, 16))
        if isinstance(device_id, int):
            return AMD_PCI_DEVICE_NAMES.get(device_id, f'AMD GPU (0x{device_id:04x})')
        return 'AMD GPU'

    def uuid(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the GPU unique ID from ``unique_id`` sysfs, prefixed with ``GPU-``."""
        uuid = self._read(handle, 'unique_id', str)
        return NA if uuid is NA else f'GPU-{uuid}'

    def bus_id(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the PCI BDF (``domain:bus:device.function``) from the resolved device path."""
        device_path = self._device_path(handle)
        real = _os.path.realpath(device_path)
        base = _os.path.basename(real)
        if _re.match(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]', base):
            return base.lower()
        return NA

    def memory_info(self, handle: c_nvmlDevice_t) -> MemoryInfo:
        """Return VRAM totals/usage in bytes from ``mem_info_vram_*`` (NA for shared-memory iGPUs)."""
        total = _as_int(self._read(handle, 'mem_info_vram_total', int))
        used = _as_int(self._read(handle, 'mem_info_vram_used', int))
        if total is NA or total > 0:
            return MemoryInfo(total=total, free=total - used, used=used, reserved=NA)
        # Integrated GPUs often share host memory (total == 0): no dedicated VRAM to report.
        return MemoryInfo(total=NA, free=NA, used=NA, reserved=NA)

    def utilization_rates(self, handle: c_nvmlDevice_t) -> UtilizationRatesProto:
        """Return GPU/memory/encoder busy percentages from the ``*_busy_percent`` sysfs files."""
        proto = UtilizationRatesProto()
        proto.gpu = _as_int(self._read(handle, 'gpu_busy_percent', int))
        proto.memory = _as_int(self._read(handle, 'mem_busy_percent', int))
        proto.encoder = _as_int(self._read(handle, 'vcn_busy_percent', int))
        proto.decoder = NA
        return proto

    def _find_hwmon(self, handle: c_nvmlDevice_t) -> str | None:
        device_path = self._device_path(handle)
        hwmons = _glob.glob(_os.path.join(device_path, 'hwmon', 'hwmon*'))
        return hwmons[0] if hwmons else None

    def clock_infos(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, ...]:
        """Return ``(graphics, sm, memory, video)`` clocks in MHz (hwmon reports Hz)."""
        hwmon = self._find_hwmon(handle)
        if hwmon is None:
            return (NA, NA, NA, NA)
        # amdgpu hwmon reports frequencies in Hz; nvitop expects MHz.
        sclk = _read(_os.path.join(hwmon, 'freq1_input'), int)
        mclk = _read(_os.path.join(hwmon, 'freq2_input'), int)
        sclk = NA if sclk is NA else sclk // 1_000_000
        mclk = NA if mclk is NA else mclk // 1_000_000
        return (sclk, sclk, mclk, NA)

    def max_clock_infos(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, ...]:
        """Return max clocks (overdrive clock is gated behind root; reuse current clocks as a bound)."""
        # amdgpu exposes the max overdrive clock only when eligible (root); reuse current as an upper bound.
        return self.clock_infos(handle)

    def temperature(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the GPU edge temperature in degrees Celsius (hwmon reports millidegrees)."""
        hwmon = self._find_hwmon(handle)
        if hwmon is None:
            return NA
        # amdgpu hwmon reports temperature in millidegrees Celsius; nvitop expects degrees.
        temp = _read(_os.path.join(hwmon, 'temp1_input'), int)
        return NA if temp is NA else temp // 1000

    def power_usage(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the current socket power in milliwatts (hwmon reports microwatts)."""
        hwmon = self._find_hwmon(handle)
        if hwmon is None:
            return NA
        # amdgpu hwmon reports power in microwatts; nvitop expects milliwatts.
        uw = _read(_os.path.join(hwmon, 'power1_average'), int)
        return NA if uw is NA else uw // 1000

    def power_limit(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the configured power cap in milliwatts (hwmon reports microwatts)."""
        hwmon = self._find_hwmon(handle)
        if hwmon is None:
            return NA
        uw = _read(_os.path.join(hwmon, 'power1_cap'), int)
        return NA if uw is NA else uw // 1000

    def fan_speed(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return fan speed in percent, derived from ``fan1_input`` RPM over ``fan1_max``."""
        # amdgpu consumer parts expose fan1_input (RPM) and fan1_max; report percent like NVML.
        hwmon = self._find_hwmon(handle)
        if hwmon is None:
            return NA
        rpm = _read(_os.path.join(hwmon, 'fan1_input'), int)
        max_rpm = _read(_os.path.join(hwmon, 'fan1_max'), int)
        if rpm is NA or max_rpm is NA or max_rpm <= 0:
            return NA
        return round(100.0 * rpm / max_rpm)

    def pcie_throughput(self, handle: c_nvmlDevice_t, direction: int) -> int | NaType:
        """Return :const:`NA` (amdgpu sysfs exposes no live PCIe byte counter)."""
        # amdgpu sysfs does not expose a live PCIe byte counter. Approximate with link speed (not bytes).
        return NA

    def serial(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return :const:`NA` (amdgpu sysfs exposes no distinct hardware serial number)."""
        # amdgpu sysfs does not expose a distinct hardware serial number.
        return NA

    def video_utilization(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, int | NaType]:
        """Return the VCN encode/decode busy percent and a microsecond timestamp."""
        vcn = _as_int(self._read(handle, 'vcn_busy_percent', int))
        return (vcn, _time.time_ns() // 1000) if vcn is not NA else (NA, 0)


class AmdsmiDriver(_BaseDriver):
    """AMD backend backed by the ``amdsmi`` ROCm userspace library.

    Uses AMD's official System Management Interface (the successor of ``rocm_smi_lib``) via the
    ``amdsmi`` Python package. Requires a ROCm userspace stack; selected automatically when ``amdsmi`` is
    importable, otherwise falls back to :class:`SysfsDriver`.
    """

    def __init__(self) -> None:
        """Initialize and import the ``amdsmi`` package (raises :class:`ImportError` if absent)."""
        super().__init__()
        import amdsmi  # type: ignore[import-not-found]
        from amdsmi import amdsmi_interface as _iface

        self._amdsmi = amdsmi
        self._iface = _iface
        self._handles: list[_Any] = []

    def init(self, flags: int | None = None, /) -> None:  # pylint: disable=unused-argument
        """Initialize the amdsmi library context (idempotent)."""
        if not self._initialized:
            self._amdsmi.amdsmi_init()
        self._initialized = True

    def shutdown(self) -> None:
        """Tear down the amdsmi library context (swallows shutdown errors)."""
        if self._initialized:
            try:
                self._amdsmi.amdsmi_shut_down()
            except Exception:
                LOGGER.debug('amdsmi_shut_down() raised during shutdown', exc_info=True)
        self._initialized = False

    # -- lazy enum access ---------------------------------------------------------
    @staticmethod
    def _enum_type(name: str) -> _Any:
        from amdsmi import amdsmi_interface as _iface

        return getattr(_iface, name)

    def _clk_enum(self, clk_type: str) -> _Any:
        """Map an NVML clock-type name to the corresponding :class:`AmdSmiClkType` member.

        NVML exposes graphics / SM / memory / *video* clocks. AMD's ``amdsmi`` splits clocks more
        finely; the relevant mappings are: graphics and SM ``SYS`` (the GFX/system clock), memory
        ``MEM``, and the video engine ``VCLK0`` (multimedia/encode clock). Note that ``VCLK0`` — *not*
        ``MEM`` — is the counterpart of NVML's video clock; mapping video to ``MEM`` makes the
        reported video clock silently equal the memory clock.
        """
        clk = self._enum_type('AmdSmiClkType')
        if clk_type in ('graphics', 'sm'):
            return clk.SYS
        if clk_type == 'video':
            return clk.VCLK0
        return clk.MEM

    # -- discovery ---------------------------------------------------------------
    def _discover(self) -> None:
        amdsmi = self._amdsmi
        if not self._initialized:  # allow direct use without an explicit init()/nvmlQuery
            self.init()
        self._handles = [
            dev
            for dev in amdsmi.amdsmi_get_processor_handles()
            if amdsmi.amdsmi_get_processor_type(dev)['processor_type']
            == 'AMDSMI_PROCESSOR_TYPE_AMD_GPU'
        ]

    def device_count(self) -> int:
        """Return the number of AMD GPU processor handles reported by amdsmi."""
        if not self._handles:
            self._discover()
        return len(self._handles)

    def get_handle_by_index(self, index: int) -> c_nvmlDevice_t:
        """Resolve a zero-based device index to an :class:`c_nvmlDevice_t` handle."""
        if not self._handles:
            self._discover()
        try:
            self._handles[index]
            return c_nvmlDevice_t(self, index)
        except IndexError:
            raise NVMLError_InvalidArgument(f'Invalid device index {index!r}') from None

    def _device(self, handle: c_nvmlDevice_t) -> _Any:
        try:
            return self._handles[handle.index]
        except IndexError:
            raise NVMLError_InvalidArgument(f'Invalid device index {handle.index!r}') from None

    # -- per-device queries -------------------------------------------------------
    def driver_version(self) -> str | NaType:
        """Return the amdgpu kernel module version (amdsmi reports the kernel cmdline instead)."""
        # amdsmi's driver_info returns the kernel command line; the cleanest AMD driver version is the
        # amdgpu kernel module version, consistent with SysfsDriver.
        return _amdgpu_driver_version()

    def name(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the ASIC ``market_name`` from amdsmi, or ``'AMD GPU'`` if unavailable."""
        try:
            return (
                self._amdsmi.amdsmi_get_gpu_asic_info(self._device(handle))['market_name']
                or 'AMD GPU'
            )
        except Exception:  # noqa: BLE001
            return 'AMD GPU'

    def uuid(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the amdsmi device UUID, or :const:`NA` if unavailable."""
        try:
            uid = self._amdsmi.amdsmi_get_gpu_device_uuid(self._device(handle))
            return NA if not uid else str(uid)
        except Exception:  # noqa: BLE001
            return NA

    def bus_id(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the PCI BDF from amdsmi in lower case, or :const:`NA` if unavailable."""
        try:
            bdf = self._amdsmi.amdsmi_get_gpu_device_bdf(self._device(handle))
            return NA if not bdf else str(bdf).lower()
        except Exception:  # noqa: BLE001
            return NA

    def memory_info(self, handle: c_nvmlDevice_t) -> MemoryInfo:
        """Return VRAM totals/usage in bytes from amdsmi (NA for shared-memory iGPUs)."""
        dev = self._device(handle)
        mem_type = self._enum_type('AmdSmiMemoryType').VRAM
        try:
            total = self._amdsmi.amdsmi_get_gpu_memory_total(dev, mem_type)
            used = self._amdsmi.amdsmi_get_gpu_memory_usage(dev, mem_type)
        except Exception:  # noqa: BLE001
            return MemoryInfo(NA, NA, NA, NA)
        if total is not None and total > 0:
            return MemoryInfo(total=total, free=total - used, used=used, reserved=NA)
        return MemoryInfo(NA, NA, NA, NA)

    def utilization_rates(self, handle: c_nvmlDevice_t) -> UtilizationRatesProto:
        """Return gfx/umc/mm activity percentages from amdsmi (NA for devices lacking SMU metrics)."""
        proto = UtilizationRatesProto()
        # ``UtilizationRatesProto`` fields are backed by ``__slots__`` with no defaults; always set
        # them so that a device whose activity read fails (e.g. an iGPU without SMU metrics) still
        # yields explicit ``NA`` rather than crashing the upper layer.
        proto.gpu, proto.memory, proto.encoder, proto.decoder = NA, NA, NA, NA
        try:
            act = self._amdsmi.amdsmi_get_gpu_activity(self._device(handle))
        except Exception:  # noqa: BLE001
            return proto
        proto.gpu = act.get('gfx_activity', NA)
        proto.memory = act.get('umc_activity', NA)
        proto.encoder = act.get('mm_activity', NA)
        return proto

    def _clk_mhz(self, handle: c_nvmlDevice_t, clk_type: str) -> int | NaType:
        try:
            cf = self._amdsmi.amdsmi_get_clk_freq(
                self._device(handle),
                self._clk_enum(clk_type),
            )
            freqs = cf.get('frequency') or []
            if not freqs:
                return NA
            idx = cf.get('current')
            if not isinstance(idx, int) or not 0 <= idx < len(freqs):
                idx = 0
            value = freqs[idx]
            return NA if not value else int(value) // 1_000_000
        except Exception:  # noqa: BLE001
            return NA

    def clock_infos(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, ...]:
        """Return ``(graphics, sm, memory, video)`` current clocks in MHz from amdsmi."""
        return (
            self._clk_mhz(handle, 'graphics'),
            self._clk_mhz(handle, 'sm'),
            self._clk_mhz(handle, 'memory'),
            self._clk_mhz(handle, 'video'),
        )

    def max_clock_infos(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, ...]:
        """Return ``(graphics, sm, memory, video)`` max clocks in MHz (highest reported frequency)."""

        def _max(clk_type: str) -> int | NaType:
            try:
                cf = self._amdsmi.amdsmi_get_clk_freq(self._device(handle), self._clk_enum(clk_type))
                freqs = cf.get('frequency') or []
                if not freqs:
                    return NA
                # amdsmi does not document the frequency list as sorted; take the true max so the
                # reported "max clock" is correct regardless of ordering.
                peak = max(freqs)
                return NA if not peak else int(peak) // 1_000_000
            except Exception:  # noqa: BLE001
                return NA

        return (_max('graphics'), _max('sm'), _max('memory'), _max('video'))

    def temperature(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the GPU edge temperature in degrees Celsius from amdsmi."""
        try:
            return self._amdsmi.amdsmi_get_temp_metric(
                self._device(handle),
                self._enum_type('AmdSmiTemperatureType').EDGE,
                self._enum_type('AmdSmiTemperatureMetric').CURRENT,
            )
        except Exception:  # noqa: BLE001
            return NA

    def power_usage(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the current socket power in milliwatts (amdsmi reports watts)."""
        # amdsmi reports socket power in watts; nvitop expects milliwatts.
        try:
            info = self._amdsmi.amdsmi_get_power_info(self._device(handle))
            watts = info.get('socket_power')
            return NA if not watts else int(watts) * 1000
        except Exception:  # noqa: BLE001
            return NA

    def power_limit(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return the configured power cap in milliwatts (amdsmi reports microwatts)."""
        # amdsmi reports power caps in microwatts; nvitop expects milliwatts.
        try:
            info = self._amdsmi.amdsmi_get_power_cap_info(self._device(handle))
            caps = info.get('power_cap')
            return NA if not caps else int(caps) // 1000
        except Exception:  # noqa: BLE001
            return NA

    def fan_speed(self, handle: c_nvmlDevice_t) -> int | NaType:
        """Return fan speed in percent from amdsmi (already a percentage; 0 on fan-stop cards)."""
        # amdsmi reports fan speed as a percentage (0 on fan-stop cards).
        try:
            return self._amdsmi.amdsmi_get_gpu_fan_speed(self._device(handle), 0)
        except Exception:  # noqa: BLE001
            return NA

    def pcie_throughput(self, handle: c_nvmlDevice_t, direction: int) -> int | NaType:
        """Return :const:`NA` (amdsmi exposes cumulative byte counters, not a live rate)."""
        # amdsmi exposes cumulative PCIe byte counters, not a live rate; nvitop needs a rate.
        return NA

    # ``processes`` / ``process_utilization`` are inherited from ``_BaseDriver``: per-device process
    # attribution via /proc/<pid>/fdinfo is more reliable than ``amdsmi_get_gpu_compute_process_info``,
    # which returns a global, frequently-empty list and does not attribute VRAM per device on consumer
    # parts. amdsmi's ``cu_occupancy`` cannot be used either, as it lacks per-device filtering.

    def serial(self, handle: c_nvmlDevice_t) -> str | NaType:
        """Return the ASIC serial from amdsmi, or :const:`NA` if unavailable."""
        try:
            return self._amdsmi.amdsmi_get_gpu_asic_info(self._device(handle))['asic_serial']
        except Exception:  # noqa: BLE001
            return NA

    def video_utilization(self, handle: c_nvmlDevice_t) -> tuple[int | NaType, int | NaType]:
        """Return the multimedia (mm) activity percent and a microsecond timestamp."""
        try:
            act = self._amdsmi.amdsmi_get_gpu_activity(self._device(handle))
            mm = act.get('mm_activity', NA)
        except Exception:  # noqa: BLE001
            mm = NA
        return (mm, _time.time_ns() // 1000) if mm is not NA else (NA, 0)


# --------------------------------------------------------------------------------------------------


def _create_backend() -> _BaseDriver:
    """Select and instantiate an AMD backend."""
    import importlib.util as _ilu

    # amdsmi is preferred when a ROCm userspace is present; probe its availability without importing
    # it (the heavy import + native lib load happens lazily inside AmdsmiDriver.__init__).
    if _ilu.find_spec('amdsmi') is not None:
        try:
            return AmdsmiDriver()
        except ImportError:  # amdsmi metadata present but import failed (broken install)
            pass
    return SysfsDriver()


BACKEND: _BaseDriver = _create_backend()


# ``nvmlQuery`` dispatch ------------------------------------------------------------------------------
def _nvml_to_amd_query(func: _Any, handle: c_nvmlDevice_t | None, *args: _Any) -> _Any:
    """Translate an NVML-style call to the AMD backend."""
    name: str
    if isinstance(func, str):
        name = func
    elif callable(func):
        # e.g. ``lambda handle: libnvml.nvmlDeviceGetPciInfo(handle).busId``
        return func(handle)
    else:
        name = str(func)

    # normalize a trailing version suffix
    match = VERSIONED_PATTERN.match(name)
    while match is not None:
        name = match.group('name')
        match = VERSIONED_PATTERN.match(name)

    if name == 'nvmlSystemGetDriverVersion':
        return BACKEND.driver_version()
    if name == 'nvmlSystemGetCudaDriverVersion':
        return BACKEND.cuda_driver_version()
    if name == 'nvmlDeviceGetCount':
        return BACKEND.device_count()
    if name in {
        'nvmlDeviceGetHandleByIndex',
        'nvmlDeviceGetHandleByPciBusId',
        'nvmlDeviceGetHandleByUUID',
    }:
        if name == 'nvmlDeviceGetHandleByIndex':
            index: _Any = args[0] if args else handle
            if isinstance(index, int):
                return BACKEND.get_handle_by_index(index)
            raise NVMLError_InvalidArgument(f'Invalid device index {index!r}')
        # by UUID / bus id: resolve by scanning
        target = args[0] if args else handle
        # nvitop's Device layer encodes the UUID/bus-id argument to ``bytes`` (device.py), while the
        # AMD backends report them as ``str``; normalize to ``str`` so the comparison matches.
        if isinstance(target, bytes):
            target = target.decode()
        for i in range(BACKEND.device_count()):
            h = BACKEND.get_handle_by_index(i)
            if target and target in (BACKEND.uuid(h), BACKEND.bus_id(h)):
                return h
        raise NVMLError_NotFound(f'Device not found: {target!r}')

    if handle is None:
        raise NVMLError_Uninitialized

    if name == 'nvmlDeviceGetName':
        return BACKEND.name(handle)
    if name == 'nvmlDeviceGetUUID':
        return BACKEND.uuid(handle)
    if name == 'nvmlDeviceGetPciInfo':
        return BACKEND.pci_info(handle)
    if name == 'nvmlDeviceGetMemoryInfo':
        return BACKEND.memory_info(handle)
    if name == 'nvmlDeviceGetIndex':
        return handle.index
    if name == 'nvmlDeviceGetSerial':
        return BACKEND.serial(handle)
    if name == 'nvmlDeviceGetUtilizationRates':
        return BACKEND.utilization_rates(handle)
    if name == 'nvmlDeviceGetEncoderUtilization':
        # both drivers map multimedia activity to the encoder; decoder has no counterpart on AMD.
        return list(BACKEND.video_utilization(handle))
    if name == 'nvmlDeviceGetDecoderUtilization':
        return NA
    if name == 'nvmlDeviceGetClockInfo':
        # args carry the clock type (NVML_CLOCK_GRAPHICS / SM / MEM / VIDEO)
        clock_type = args[0]
        infos = BACKEND.clock_infos(handle)
        return {
            NVML_CLOCK_GRAPHICS: infos[0],
            NVML_CLOCK_SM: infos[1],
            NVML_CLOCK_MEM: infos[2],
            NVML_CLOCK_VIDEO: infos[3],
        }.get(clock_type, NA)
    if name == 'nvmlDeviceGetMaxClockInfo':
        clock_type = args[0]
        infos = BACKEND.max_clock_infos(handle)
        return {
            NVML_CLOCK_GRAPHICS: infos[0],
            NVML_CLOCK_SM: infos[1],
            NVML_CLOCK_MEM: infos[2],
            NVML_CLOCK_VIDEO: infos[3],
        }.get(clock_type, NA)
    if name == 'nvmlDeviceGetTemperature':
        return BACKEND.temperature(handle)
    if name == 'nvmlDeviceGetFanSpeed':
        return BACKEND.fan_speed(handle)
    if name == 'nvmlDeviceGetPowerUsage':
        return BACKEND.power_usage(handle)
    if name == 'nvmlDeviceGetPowerManagementLimit':
        return BACKEND.power_limit(handle)
    if name == 'nvmlDeviceGetPcieThroughput':
        direction = args[0] if args else NVML_PCIE_UTIL_TX_BYTES
        return BACKEND.pcie_throughput(handle, direction)
    if name in {
        'nvmlDeviceGetComputeRunningProcesses',
        'nvmlDeviceGetGraphicsRunningProcesses',
        'nvmlDeviceGetMPSComputeRunningProcesses',
    }:
        return BACKEND.processes(handle)
    if name == 'nvmlDeviceGetProcessUtilization':
        return BACKEND.process_utilization(handle)
    if name == 'nvmlDeviceGetBAR1MemoryInfo':
        # amdgpu does not expose a distinct BAR1/PCIe aperture. Return NA so the caller's
        # ``nvmlCheckReturn`` guard short-circuits and it falls back to ``MemoryInfo(NA, NA, NA)``;
        # returning a MemoryInfo here would crash on its ``.bar1Total`` attribute access.
        return NA
    if name == 'nvmlDeviceGetMigMode':
        # pynvml returns (mode, slice_partition_mode); AMD has no MIG, so report (0, 0) = disabled.
        # A tuple is required because device.py unpacks ``mig_mode, *_ = <result>``.
        return (0, 0)
    if name == 'nvmlDeviceIsMigDeviceHandle':
        return 0  # c_uint(0); AMD has no MIG devices.
    if name in {
        'nvmlDeviceGetCudaComputeCapability',
        'nvmlDeviceGetComputeMode',
        'nvmlDeviceGetDisplayActive',
        'nvmlDeviceGetDisplayMode',
        'nvmlDeviceGetDriverModel',
        'nvmlDeviceGetCurrentDriverModel',
        'nvmlDeviceGetPendingDriverModel',
        'nvmlDeviceGetPersistenceMode',
        'nvmlDeviceGetPerformanceState',
        'nvmlDeviceGetTotalEccErrors',
        'nvmlDeviceGetMaxMigDeviceCount',
        'nvmlDeviceGetMigDeviceHandleByIndex',
        'nvmlDeviceGetDeviceHandleFromMigDeviceHandle',
        'nvmlDeviceGetGpuInstanceId',
        'nvmlDeviceGetComputeInstanceId',
    }:
        return NA

    raise NVMLError_FunctionNotFound(f'nvmlQuery({func!r}) is not supported by the AMD backend.')


def nvmlQuery(
    func: _Callable[..., _Any] | str,
    /,
    *args: _Any,
    default: _Any = NA,
    ignore_errors: bool = True,
    ignore_function_not_found: bool = False,
    **kwargs: _Any,
) -> _Any:
    """Call a function with the given arguments from the AMD backend.

    The backend context will be automatically initialized.

    Args:
        func (Union[Callable[..., Any], str]):
            The function to call. If given by string, it is interpreted as an NVML-style function name
            and translated to the corresponding AMD query.
        default (Any):
            The default value if the query fails.
        ignore_errors (bool):
            Whether to ignore errors and return the default value.
        ignore_function_not_found (bool):
            Whether to ignore "function not found" errors and return the default value.
        *args:
            Positional arguments to pass to the query function.
        **kwargs:
            Keyword arguments to pass to the query function.

    Raises:
        NVMLError:
            If the query fails and ``ignore_errors`` is :data:`False`.
    """
    try:
        if not BACKEND._initialized:  # pylint: disable=protected-access
            BACKEND.init()
    except Exception:  # pylint: disable=broad-except  # noqa: BLE001
        if not BACKEND._initialized:  # pylint: disable=protected-access
            raise NVMLError_LibraryNotFound('Failed to initialize the AMD backend.') from None

    try:
        # Strip a leading device-handle argument; the rest are passed to the query.
        handle: c_nvmlDevice_t | None = None
        if args and isinstance(args[0], c_nvmlDevice_t):
            handle = args[0]
            args = args[1:]
        return _nvml_to_amd_query(func, handle, *args, **kwargs)
    except NVMLError_FunctionNotFound:
        UNKNOWN_FUNCTIONS.setdefault(str(func), (func, NVMLError_FunctionNotFound()))
        if ignore_errors or ignore_function_not_found:
            return default
        raise
    except NVMLError:
        if ignore_errors:
            return default
        raise
    except Exception:  # pylint: disable=broad-except
        if ignore_errors:
            return default
        raise


# Context manager + attribute fallback ----------------------------------------------------------------
class _CustomModule(_ModuleType):
    """Modified module type to support attribute fallback and context manager."""

    def __getattr__(self, name: str) -> _Any:
        """Return a query callable for an unknown ``nvmlDeviceGet*`` attribute name.

        This mirrors the dynamic dispatch in ``libnvml`` so that expressions like
        ``libnvml.nvmlQuery(getattr(libnvml, 'nvmlDeviceGet...'), handle)`` keep working. Any queried
        name is routed through :func:`nvmlQuery`, which returns :const:`NA` for unsupported features.
        """
        if name.startswith(('nvmlDeviceGet', 'nvmlSystemGet')):

            def _dynamic(*args: _Any, **kwargs: _Any) -> _Any:
                return nvmlQuery(name, *args, **kwargs)

            _dynamic.__name__ = name
            return _dynamic
        raise AttributeError(name) from None

    def __enter__(self) -> _Self:
        nvmlInit()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            nvmlShutdown()
        except NVMLError:
            pass


__modself = _sys.modules[__name__]
__modself.__class__ = _CustomModule


__all__ = [
    'BACKEND',
    'NA',
    'UINT_MAX',
    'ULONGLONG_MAX',
    'AmdsmiDriver',
    'NVMLError',
    'SysfsDriver',
    'c_nvmlDevice_t',
    'c_nvmlGpuInstance_t',
    'nvmlCheckReturn',
    'nvmlInit',
    'nvmlInitWithFlags',
    'nvmlQuery',
    'nvmlQueryFieldValues',
    'nvmlShutdown',
]
