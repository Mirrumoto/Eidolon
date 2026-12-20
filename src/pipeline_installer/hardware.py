"""GPU, RAM and disk detection (Windows). NVIDIA via nvidia-smi, everything else via DXGI."""
from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import uuid
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

GB = 1024 ** 3
VENDOR_IDS = {0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel"}
MIN_DEDICATED_GB = 4.0  # below this an adapter is treated as integrated graphics


@dataclass
class GpuInfo:
    id: str  # stable key such as "nvidia:0"
    vendor: str  # nvidia | amd | intel | other
    name: str
    total_gb: float
    free_gb: Optional[float]
    driver: Optional[str] = None
    vendor_index: int = 0  # n-th card of this vendor; used for CUDA/HIP_VISIBLE_DEVICES
    gfx: Optional[str] = None  # AMD architecture, e.g. gfx1100
    integrated: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class HardwareReport:
    gpus: list[GpuInfo]
    ram_gb: float
    errors: list[str] = field(default_factory=list)
    simulated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def by_id(self, gpu_id: str) -> Optional[GpuInfo]:
        return next((g for g in self.gpus if g.id == gpu_id), None)


# ---------------------------------------------------------------------------
# NVIDIA
# ---------------------------------------------------------------------------
_NVSMI_CANDIDATES = (
    "nvidia-smi",
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)


def parse_nvidia_smi(output: str) -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx, name, total_mib, free_mib, driver = parts[0], ",".join(parts[1:-3]), parts[-3], parts[-2], parts[-1]
        try:
            gpus.append(
                GpuInfo(
                    id=f"nvidia:{int(idx)}",
                    vendor="nvidia",
                    name=name,
                    total_gb=round(float(total_mib) / 1024, 2),
                    free_gb=round(float(free_mib) / 1024, 2),
                    driver=driver,
                    vendor_index=int(idx),
                )
            )
        except ValueError:
            continue
    return gpus


def detect_nvidia() -> list[GpuInfo]:
    for exe in _NVSMI_CANDIDATES:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
        if out.returncode == 0:
            return parse_nvidia_smi(out.stdout)
    return []


# ---------------------------------------------------------------------------
# DXGI (AMD, Intel and anything else)
# ---------------------------------------------------------------------------
class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text: str) -> _GUID:
    u = uuid.UUID(text)
    return _GUID(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))


class _AdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", wintypes.UINT),
        ("DeviceId", wintypes.UINT),
        ("SubSysId", wintypes.UINT),
        ("Revision", wintypes.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("LuidLow", wintypes.DWORD),
        ("LuidHigh", wintypes.LONG),
        ("Flags", wintypes.UINT),
    ]


def _method(obj: int, index: int, restype, *argtypes):
    vtbl = ctypes.cast(ctypes.c_void_p(obj), ctypes.POINTER(ctypes.c_void_p))[0]
    fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[index]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn)


def _release(obj: int) -> None:
    _method(obj, 2, ctypes.c_ulong)(obj)


def parse_gpu_usage(raw: str) -> dict[int, float]:
    """Sum 'Dedicated Usage' per adapter LUID from the Get-CimInstance JSON, in GB."""
    rows = json.loads(raw) if raw.strip() else []
    if isinstance(rows, dict):
        rows = [rows]
    usage: dict[int, float] = {}
    for row in rows:
        m = re.match(r"luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_\d+", str(row.get("Name", "")), re.I)
        if m:
            luid = (int(m.group(1), 16) << 32) | int(m.group(2), 16)
            usage[luid] = usage.get(luid, 0.0) + float(row.get("DedicatedUsage") or 0) / GB
    return usage


def gpu_dedicated_usage() -> dict[int, float]:
    """System-wide VRAM in use per adapter. DXGI's own CurrentUsage only counts this process, so it cannot be used."""
    cmd = ("Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUAdapterMemory | "
           "Select-Object Name,DedicatedUsage | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
            capture_output=True, text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return parse_gpu_usage(out.stdout) if out.returncode == 0 else {}
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return {}


def detect_dxgi() -> list[dict[str, Any]]:
    """Return every hardware adapter DXGI can see: name, vendor, dedicated VRAM and free VRAM (None if unknown)."""
    factory = ctypes.c_void_p()
    iid = _guid("770aae78-f26f-4dba-a829-253c83d1b387")  # IDXGIFactory1
    hr = ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
    if hr != 0 or not factory.value:
        raise OSError(f"CreateDXGIFactory1 failed (0x{hr & 0xFFFFFFFF:08x})")

    adapters: list[dict[str, Any]] = []
    try:
        i = 0
        while True:
            adapter = ctypes.c_void_p()
            if _method(factory.value, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(
                factory.value, i, ctypes.byref(adapter)
            ) != 0:
                break  # DXGI_ERROR_NOT_FOUND ends the list
            i += 1
            try:
                desc = _AdapterDesc1()
                _method(adapter.value, 10, ctypes.c_long, ctypes.POINTER(_AdapterDesc1))(adapter.value, ctypes.byref(desc))
                if desc.Flags & 2:  # DXGI_ADAPTER_FLAG_SOFTWARE
                    continue
                adapters.append(
                    {
                        "name": desc.Description.strip(),
                        "vendor_id": desc.VendorId,
                        "dedicated_gb": desc.DedicatedVideoMemory / GB,
                        "luid": ((desc.LuidHigh & 0xFFFFFFFF) << 32) | desc.LuidLow,
                        "free_gb": None,
                    }
                )
            finally:
                _release(adapter.value)
    finally:
        _release(factory.value)

    usage = gpu_dedicated_usage() if adapters else {}
    for a in adapters:
        if a["luid"] in usage:
            a["free_gb"] = max(0.0, a["dedicated_gb"] - usage[a["luid"]])
    return adapters


def resolve_gfx(name: str, name_map: list[dict[str, str]]) -> Optional[str]:
    upper = name.upper()
    for entry in name_map:
        if entry["match"].upper() in upper:
            return entry["gfx"]
    return None


def gpus_from_dxgi(adapters: list[dict[str, Any]], name_map: list[dict[str, str]]) -> list[GpuInfo]:
    counters: dict[str, int] = {}
    gpus: list[GpuInfo] = []
    for a in adapters:
        vendor = VENDOR_IDS.get(a["vendor_id"], "other")
        if vendor == "nvidia":
            continue  # nvidia-smi is the source of truth for NVIDIA
        idx = counters.get(vendor, 0)
        counters[vendor] = idx + 1
        total = round(a["dedicated_gb"], 2)
        gpu = GpuInfo(
            id=f"{vendor}:{idx}",
            vendor=vendor,
            name=a["name"],
            total_gb=total,
            free_gb=round(a["free_gb"], 2) if a["free_gb"] is not None else None,
            vendor_index=idx,
            integrated=total < MIN_DEDICATED_GB,
        )
        if vendor == "amd":
            gpu.gfx = resolve_gfx(a["name"], name_map)
        gpus.append(gpu)
    return gpus


# ---------------------------------------------------------------------------
# System memory and disk
# ---------------------------------------------------------------------------
class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def system_ram_gb() -> float:
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.ullTotalPhys / GB, 1)


def disk_free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return round(shutil.disk_usage(p).free / GB, 1)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def detect_hardware(name_map: list[dict[str, str]]) -> HardwareReport:
    errors: list[str] = []
    gpus: list[GpuInfo] = []
    dxgi: list[dict[str, Any]] = []
    try:
        dxgi = detect_dxgi()
    except Exception as exc:  # DXGI missing or blocked; NVIDIA can still work
        errors.append(f"Windows graphics query failed: {exc}")

    nvidia = detect_nvidia()
    gpus.extend(nvidia)
    gpus.extend(gpus_from_dxgi(dxgi, name_map))

    if not nvidia and any(a["vendor_id"] == 0x10DE for a in dxgi):
        for a in dxgi:
            if a["vendor_id"] == 0x10DE:
                gpus.append(GpuInfo(id="nvidia:?", vendor="nvidia", name=a["name"], total_gb=round(a["dedicated_gb"], 2),
                                    free_gb=a["free_gb"], notes=["NVIDIA driver tools (nvidia-smi) were not found. Install the NVIDIA driver."]))
    try:
        ram = system_ram_gb()
    except Exception:
        ram = 0.0
    return HardwareReport(gpus=gpus, ram_gb=ram, errors=errors)


def simulated_report(profile: str) -> HardwareReport:
    def nv(i: int, name: str, total: float, free: float) -> GpuInfo:
        return GpuInfo(f"nvidia:{i}", "nvidia", name, total, free, "566.03", i)

    def amd(i: int, name: str, total: float, free: float, gfx: Optional[str]) -> GpuInfo:
        return GpuInfo(f"amd:{i}", "amd", name, total, free, None, i, gfx)

    profiles: dict[str, HardwareReport] = {
        "nvidia-12": HardwareReport([nv(0, "NVIDIA GeForce RTX 3060", 12.0, 10.6)], 32.0),
        "nvidia-16": HardwareReport([nv(0, "NVIDIA GeForce RTX 4080", 16.0, 14.6)], 32.0),
        "nvidia-24": HardwareReport([nv(0, "NVIDIA GeForce RTX 4090", 24.0, 22.5)], 64.0),
        "amd-16": HardwareReport([amd(0, "AMD Radeon RX 7800 XT", 16.0, 14.8, "gfx1101")], 32.0),
        "amd-24": HardwareReport([amd(0, "AMD Radeon RX 7900 XTX", 24.0, 22.9, "gfx1100")], 64.0),
        "dual": HardwareReport([amd(0, "AMD Radeon RX 7900 XTX", 24.0, 22.9, "gfx1100"),
                                nv(0, "NVIDIA GeForce RTX 4070", 12.0, 11.0)], 64.0),
        "unsupported": HardwareReport([amd(0, "AMD Radeon RX 6700 XT", 12.0, 11.0, None),
                                       GpuInfo("amd:1", "amd", "AMD Radeon(TM) Graphics", 0.5, 0.4, None, 1, None, True)], 16.0),
        "low-free": HardwareReport([nv(0, "NVIDIA GeForce RTX 3060", 12.0, 7.5)], 16.0),
        "small": HardwareReport([nv(0, "NVIDIA GeForce GTX 1660", 6.0, 5.2)], 16.0),
        "none": HardwareReport([], 16.0),
    }
    if profile not in profiles:
        raise KeyError(f"Unknown profile {profile!r}. Choose from: {', '.join(profiles)}")
    report = profiles[profile]
    report.simulated = True
    return report


SIMULATION_PROFILES = ["nvidia-12", "nvidia-16", "nvidia-24", "amd-16", "amd-24", "dual", "unsupported", "low-free", "small", "none"]
