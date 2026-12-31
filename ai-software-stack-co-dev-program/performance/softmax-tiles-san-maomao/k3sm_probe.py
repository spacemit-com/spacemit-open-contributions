"""Print only non-identifying board/runtime information. No installations."""
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import k3sm_bench as b


def read_first(p):
    try:
        return Path(p).read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        return None


def probe():
    if sys.platform != "linux" or not platform.machine().startswith("riscv64"):
        sys.exit("K3 probe requires riscv64 Linux")
    allowed = sorted(os.sched_getaffinity(0))
    data = dict(model=b.cpu_info(), machine=platform.machine(), kernel=platform.release(),
                python=platform.python_version(), system=b.system_info(),
                available_GiB=round(shutil.disk_usage(".").free/2**30,2),
                ai_thread_control=Path("/proc/set_ai_thread").exists(),
                allowed=allowed, packages={}, cpus={})
    for i in allowed:
        root = Path("/sys/devices/system/cpu")/("cpu%d"%i)
        data["cpus"][i] = dict(b.cpu_details(i), **{f:read_first(root/f) for f in (
            "cpu_capacity","cpufreq/cpuinfo_max_freq","cpufreq/scaling_governor")})
    for name in ("torch","triton","numpy","pybind11","sympy","PyYAML"):
        try:
            data["packages"][name] = md.version(name)
        except md.PackageNotFoundError:
            data["packages"][name] = None
    print(json.dumps(data, indent=2))
    if "--driver" in sys.argv:
        import triton
        from triton.backends.spine_triton.driver import CPUDriver
        driver = CPUDriver()
        triton.runtime.driver.set_active(driver)
        print("Driver ready:", type(driver).__name__, b.runtime_details(driver))
        print("Target:", driver.get_current_target())


if __name__ == "__main__":
    probe()
