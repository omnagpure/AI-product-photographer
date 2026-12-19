"""Run a command and stream its output live (used from the Colab notebooks).

In Colab, `subprocess.run(...)` output from a child process does not appear in the cell, so a
failure shows only `CalledProcessError` without the real error. This prints every line as it
arrives, and on failure repeats the last lines so the cause is right above the traceback.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import deque


def run_live(cmd: list[str], tail: int = 40) -> None:
    last = deque(maxlen=tail)
    # PYTHONUNBUFFERED: Python children print immediately instead of in 8 KB blocks.
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        last.append(line)
    code = proc.wait()
    if code != 0:
        print(
            f"\n===== command failed (exit code {code}); last {len(last)} lines: =====",
            file=sys.stderr,
        )
        print("".join(last), file=sys.stderr)
        raise RuntimeError(f"Command failed with exit code {code}: {' '.join(cmd[:6])} ...")
