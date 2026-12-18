"""Optional placement history and sampled native-process GPU memory, in MiB."""

import csv
import ctypes
import fcntl
import json
import math
import os
import statistics
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from threading import Lock


active_sample = ContextVar("structppi_gpu_sample", default=None)


def smi(query):
    try:
        result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True)) if not result.returncode else []


def inventory(tokens):
    """Resolve CUDA ordinals through the driver, including non-default enumeration order."""
    ids = {}
    free = {}
    driver = ctypes.CDLL("libcuda.so.1")
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None)
    for index, token in enumerate(tokens):
        raw = (ctypes.c_ubyte * 16)()
        if get_uuid and not get_uuid(raw, index):
            ids[token] = "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
        else:
            ids[token] = f"{os.uname().nodename}:{token}"
    for row in smi("--query-gpu=uuid,memory.free"):
        if len(row) == 2 and row[1].isdigit():
            free[row[0]] = int(row[1])
    return ids, free


@lru_cache(maxsize=8192)
def msa_depth(path, mtime, size):
    with path.open("rb") as stream:
        return sum(line.startswith(b">") for line in stream)


def shape(sequences, alignments, models):
    depths = []
    for path in alignments:
        stat = path.stat()
        depths.append(msa_depth(path, stat.st_mtime_ns, stat.st_size))
    # Binning allows a nearby input to use the same calibration.
    length = sum(map(len, sequences))
    return json.dumps(dict(tokens=64 * ((length + 63) // 64), msa_log2=max(depths, default=0).bit_length(),
                           models=models), sort_keys=True)


def is_descendant(pid, ancestor):
    while pid > 1 and pid != ancestor:
        try:
            # comm is parenthesized and can contain spaces.
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
            return False
    return pid == ancestor


class MemorySample:
    def __init__(self):
        self.peaks = Counter()
        self.last = 0.0

    def poll(self, pid):
        now = time.monotonic()
        if now - self.last < 1:
            return
        self.last = now
        used = Counter()
        for row in smi("--query-compute-apps=pid,gpu_uuid,used_gpu_memory"):
            if len(row) == 3 and row[0].isdigit() and row[2].isdigit() and is_descendant(int(row[0]), pid):
                used[row[1]] += int(row[2])
        self.peaks |= used


class GPUHistory:
    def __init__(self, path, groups, visible):
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ids, self.free = inventory(visible)
        self.groups = {g: tuple(ids[d] for d in g) for g in groups}
        self.seconds = defaultdict(list)
        self.memory = defaultdict(dict)
        self.lock = Lock()
        with self.path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            stream.seek(0)
            for line in stream:
                try:
                    self.learn(json.loads(line))
                except (ValueError, TypeError, KeyError):
                    continue

    def learn(self, record):
        shapes = record["shapes"]
        if not record["complete"] or not shapes or any(s != shapes[0] for s in shapes):
            return
        key = json.dumps(shapes[0], sort_keys=True)
        devices = tuple(record["devices"])
        elapsed = float(record["seconds"])
        values = record["sampled_peak_mib"]
        if (not math.isfinite(elapsed) or elapsed <= 0 or not isinstance(values, dict)
                or any(not isinstance(v, int) or v < 0 for v in values.values())):
            return
        self.seconds[key, devices].append(elapsed / len(shapes))
        peaks = self.memory[key, devices]
        for device, mib in values.items():
            peaks[device] = max(peaks.get(device, 0), mib)

    def measure(self, group, shapes, action, succeeded, *, queue_seconds=0):
        sample = MemorySample()
        token = active_sample.set(sample)
        started = time.monotonic()
        complete = False
        try:
            result = action()
            complete = succeeded(result)
            return result
        finally:
            active_sample.reset(token)
            record = dict(devices=self.groups[group], shapes=[json.loads(s) for s in shapes],
                          seconds=round(time.monotonic() - started, 6), queue_seconds=round(queue_seconds, 6),
                          sampled_peak_mib=dict(sample.peaks),
                          complete=complete)
            with self.lock, self.path.open("a", encoding="utf-8") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                self.learn(record)

    def choose(self, available, shapes, *, ordered=False):
        """Respect case order, or prioritize slow jobs for a single complex."""
        with self.lock:
            @lru_cache(maxsize=None)
            def estimates(key):
                times = {}
                pressure = {}
                # A previously measured footprint on a peer group is a starting
                # estimate until this architecture has run the shape itself.
                by_rank = [[] for _ in next(iter(self.groups.values()))]
                for devices in self.groups.values():
                    peak = self.memory.get((key, devices), {})
                    for rank, device in enumerate(devices):
                        if device in peak:
                            by_rank[rank].append(peak[device])
                for group, devices in self.groups.items():
                    previous = self.seconds.get((key, devices))
                    if previous:
                        times[group] = statistics.median(previous)
                    peaks = self.memory.get((key, devices), {})
                    pressure[group] = max((peaks.get(d, min(by_rank[r], default=0)) / max(1, self.free[d])
                                           for r, d in enumerate(devices) if d in self.free), default=0)
                return times, pressure

            def priority(item):
                times, _ = estimates(item[1])
                return max(times.values(), default=0)

            candidates = enumerate(shapes)
            if not ordered:
                candidates = sorted(candidates, key=priority, reverse=True)
            for index, key in candidates:
                times, pressure = estimates(key)
                eligible = [g for g in self.groups if pressure[g] <= 1]
                if not eligible:
                    eligible = [min(pressure, key=pressure.get)]
                idle = [g for g in available if g in eligible]
                if idle:
                    typical = statistics.median(times.values()) if times else 0
                    group = min(idle, key=lambda g: times.get(g, typical))
                    return index, group
        return None
