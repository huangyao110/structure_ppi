"""Terminal progress shared by inference workers, independent of result files."""

import os
import sys
from contextlib import ExitStack
from threading import Lock


def enabled():
    setting = os.getenv("STRUCTPPI_PROGRESS", "auto").lower()
    if setting in ("1", "on", "true"):
        return True
    if setting in ("0", "off", "false") or os.getenv("TQDM_DISABLE", "").lower() in ("1", "on", "true"):
        return False
    return bool(sys.stderr and sys.stderr.isatty())


def console(message, *, file=None, detail=False):
    """Keep ordinary CLI messages above any active progress bar."""
    file = file or sys.stdout
    if file.isatty() and enabled():
        if detail:
            return
        from tqdm import tqdm

        tqdm.write(message, file=file)
    else:
        print(message, file=file, flush=True)


class InferenceProgress:
    """One bar per phase. Only terminal states count, including validated cache hits."""

    def __init__(self, total, label="Inference", *, disabled=False):
        self.total = total
        self.label = label
        self.active = bool(total and not disabled and enabled())
        self._stack = ExitStack()
        self._lock = Lock()
        self._seen = set()
        self._reused = 0
        self._failed = set()
        self._current = ""

    def __enter__(self):
        if self.active:
            from tqdm import tqdm
            from tqdm.contrib.logging import logging_redirect_tqdm

            self.bar = self._stack.enter_context(
                tqdm(total=self.total, desc=self.label, unit="task", dynamic_ncols=True,
                     file=sys.stderr, disable=False, miniters=1)
            )
            self._stack.enter_context(logging_redirect_tqdm())
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def _postfix(self):
        parts = [self._current] if self._current else []
        if self._reused:
            parts.append(f"reused={self._reused}")
        if self._failed:
            parts.append(f"failed={len(self._failed)}")
        self.bar.set_postfix_str(", ".join(parts), refresh=False)

    def start(self, name):
        if self.active:
            with self._lock:
                if name != self._current:
                    self._current = name
                    self._postfix()
                    self.bar.refresh()

    def finish(self, key, *, reused=False, failed=False):
        if not self.active:
            return
        with self._lock:
            # A worker can announce completion before the parent validates its files.
            if failed:
                self._failed.add(key)
            if key in self._seen:
                if failed:
                    self._postfix()
                return
            self._seen.add(key)
            self._reused += int(reused)
            if len(self._seen) == self.total:
                self._current = ""
            self._postfix()
            self.bar.update()

    def event(self, row):
        if row["status"] == "running":
            self.start(row["job"])
        elif row["status"] in ("ready", "failed"):
            self.finish(row["job"], reused=row.get("inference") == "reused", failed=row["status"] == "failed")

    def observe(self, rows):
        # Batch workers share the original task dictionaries, even when the
        # scheduler divides the seeds for a single case across several GPUs.
        if self.active:
            for row in rows:
                if row["status"] != "pending" and row.get("stage") not in ("score", "dockq"):
                    self.finish(id(row), reused=row.get("inference") == "reused", failed=row["status"] == "failed")
