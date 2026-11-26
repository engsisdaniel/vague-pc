"""Description of the computing environment, reported with the results.

The paper reports hardware, operating system and library versions together with the
running times of the fits, so that the computational cost can be reproduced.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

from . import __version__, config as C


def _memory_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or None


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def describe() -> dict:
    """Machine, operating system, library versions, code commit and data revision."""
    import numpy
    import pandas
    import scipy
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vaguepc_version": __version__, "git_commit": _git_commit(),
        "python": platform.python_version(), "numpy": numpy.__version__,
        "scipy": scipy.__version__, "pandas": pandas.__version__,
        "platform": platform.platform(), "machine": platform.machine(), "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(), "memory_gb": _memory_gb(),
        "repid_revision": C.REPID_REVISION,
    }
