"""
Duplicate stdout/stderr to a log file so long VM runs stay visible after SSH drops.
"""

from __future__ import annotations

import atexit
import os
import sys
from datetime import datetime
from typing import Optional, TextIO


class _TeeStream:
    """Write to the original stream and to a log file; flush often for remote VMs."""

    __slots__ = ("_stream", "_log", "_name")

    def __init__(self, stream: TextIO, log_file: TextIO, name: str) -> None:
        self._stream = stream
        self._log = log_file
        self._name = name

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()
        try:
            self._stream.flush()
        except Exception:
            pass
        return len(data) if isinstance(data, str) else 0

    def flush(self) -> None:
        self._stream.flush()
        self._log.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()


_log_fp: Optional[TextIO] = None
_old_stdout: Optional[TextIO] = None
_old_stderr: Optional[TextIO] = None


def setup_run_logging(log_path: str) -> str:
    """
    Tee stdout and stderr to ``log_path``. Returns the resolved path.

    Call once at process start. The log file is closed on exit.
    """
    global _log_fp, _old_stdout, _old_stderr

    if _log_fp is not None:
        return os.path.abspath(log_path)

    os.makedirs(os.path.dirname(os.path.abspath(log_path)) or ".", exist_ok=True)
    _log_fp = open(log_path, "w", encoding="utf-8", buffering=1)

    _old_stdout = sys.stdout
    _old_stderr = sys.stderr
    sys.stdout = _TeeStream(_old_stdout, _log_fp, "stdout")
    sys.stderr = _TeeStream(_old_stderr, _log_fp, "stderr")

    header = (
        f"=== Run log started {datetime.now().isoformat()} ===\n"
        f"CWD: {os.getcwd()}\n"
        f"Python: {sys.version}\n"
        f"Log file: {os.path.abspath(log_path)}\n"
        + "=" * 60
        + "\n"
    )
    _log_fp.write(header)
    _log_fp.flush()

    def _close_log() -> None:
        global _log_fp, _old_stdout, _old_stderr
        if _old_stdout is not None:
            sys.stdout = _old_stdout
        if _old_stderr is not None:
            sys.stderr = _old_stderr
        if _log_fp is not None:
            try:
                _log_fp.write(f"\n=== Run log ended {datetime.now().isoformat()} ===\n")
            except Exception:
                pass
            try:
                _log_fp.close()
            except Exception:
                pass
            _log_fp = None

    atexit.register(_close_log)
    return os.path.abspath(log_path)


def default_log_path(output_dir: str) -> str:
    """``output_dir/logs/run_YYYYmmdd_HHMMSS.log``"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(output_dir, "logs", f"run_{stamp}.log")
