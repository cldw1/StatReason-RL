"""Bounded, persistent IPC to the separately pinned Math-Verify environment."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading


class MathBridge:
    def __init__(self, python, script, packages, timeout=20):
        self.python, self.script, self.packages = str(python), str(script), packages
        self.timeout = timeout
        self.process = None
        self.lines = queue.Queue()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _recv(self, timeout):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise RuntimeError("Independent math reward worker timed out") from exc
        if line is None:
            raise RuntimeError("Independent math reward worker exited")
        return json.loads(line)

    def __enter__(self):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.process = subprocess.Popen([self.python, self.script, "worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", bufsize=1, creationflags=flags,
            cwd=str(Path(self.script).resolve().parents[1]), env={**os.environ, "PYTHONIOENCODING":"utf-8"})
        threading.Thread(target=self._read, daemon=True).start()
        try:
            if self._recv(30) != {"ready": True, "packages": self.packages}:
                raise RuntimeError("Math verifier environment changed")
        except Exception:
            self.close()
            raise
        return self

    def check(self, gold, completion, truncated):
        if self.process is None:
            raise RuntimeError("Math worker is not running")
        self.process.stdin.write(json.dumps(dict(gold=gold, completion=completion, truncated=truncated),
                                            ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        result = self._recv(self.timeout)
        status = result.get("status", "worker_error")
        if status in ("timeout", "worker_error", "gold_unparsed", "gold_ineligible") or status.endswith("_error"):
            raise RuntimeError(f"Unreliable symbolic verdict: {status}")
        if status not in ("correct", "wrong", "format_rejected", "prediction_unparsed"):
            raise RuntimeError(f"Unknown symbolic verdict: {status}")
        return result

    def close(self):
        p = self.process
        if p is None:
            return
        try:
            p.stdin.write("null\n"); p.stdin.flush(); p.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            p.wait(timeout=4)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait(timeout=3)
        p.stdout.close()
        self.process = None

    def __exit__(self, *args):
        self.close()
