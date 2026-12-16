"""Single-node CUDA device selection, exclusive dispatch and child lifetime."""

import ctypes
import os
import re
import signal
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event

if __package__:
    from . import config
    from .gpu_profile import GPUHistory, active_sample
else:
    import config
    from gpu_profile import GPUHistory, active_sample


def add_gpu_arguments(parser):
    parser.add_argument("--devices", metavar="0,1,...", help="在 CUDA_VISIBLE_DEVICES 中选择 GPU，编号从 0 开始")
    parser.add_argument("--gpus-per-fold", type=int, default=1, metavar="N",
                        help="单次预测使用的 GPU 数，默认 1。boltz-2、mol-1 和 ESMFold2 系列支持多卡")
    parser.add_argument("--gpu-profile", type=Path, metavar="JSONL",
                        help="读取并追加每批任务的耗时和显存记录")


def cuda_device_count():
    count = ctypes.c_int()
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
            raise ValueError("Cannot enumerate visible CUDA GPUs")
    except OSError as exc:
        raise ValueError("CUDA driver unavailable for --devices") from exc
    return count.value


def visible_devices():
    count = cuda_device_count()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        # CUDA stops enumerating at the first invalid entry, including -1.
        devices = []
        for value in mask.split(","):
            if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9/-]+", value):
                break
            if value in devices:
                raise ValueError("Duplicate entry in CUDA_VISIBLE_DEVICES")
            devices.append(value)
        return devices[:count]
    return list(map(str, range(count)))


def device_groups(args, models=()):
    width = args.gpus_per_fold
    if width > 1 and not config.ESMFOLD2_MODELS.isdisjoint(models) and getattr(args, "backend", None) == "python":
        raise ValueError("Python ESMFold2 supports one GPU per fold. Use --devices for independent folds.")
    if width < 1:
        raise ValueError("--gpus-per-fold must be positive")
    if width > 16:
        raise ValueError("Native backends support at most 16 GPUs per fold")
    if args.devices is None:
        if getattr(args, "gpu_profile", None):
            raise ValueError("--gpu-profile requires --devices")
        if width != 1:
            raise ValueError("--gpus-per-fold > 1 requires --devices")
        return (None,)
    values = args.devices.split(",")
    if not all(re.fullmatch(r"[0-9]+", v) for v in values):
        raise ValueError("--devices requires comma-separated nonnegative indices")
    indices = list(map(int, values))
    if len(set(indices)) != len(indices) or len(indices) % width:
        raise ValueError("--devices must be distinct and divisible into full --gpus-per-fold groups")
    visible = visible_devices()
    if max(indices) >= len(visible):
        raise ValueError(f"--devices refers outside the {len(visible)} visible CUDA devices")
    unsupported = set(models) - {"boltz-2", "mol-1"} - config.ESMFOLD2_MODELS
    if width > 1 and (unsupported or not models):
        raise ValueError("--gpus-per-fold > 1 supports boltz-2, mol-1 and esmfold2")
    selected = [visible[i] for i in indices]
    return tuple(tuple(selected[i:i + width]) for i in range(0, len(selected), width))


def load_history(args, groups):
    return GPUHistory(args.gpu_profile, groups, visible_devices()) if args.gpu_profile else None


def gpu_run(command, group, cancelled, **kwargs):
    if group is None:
        return subprocess.run(command, **kwargs)
    if cancelled.is_set():
        raise KeyboardInterrupt
    env = {**kwargs.pop("env", os.environ), "CUDA_VISIBLE_DEVICES": ",".join(group)}
    # A nested 'screen -> run -> infer' tree belongs to the outer worker.
    owns_group = "STRUCTPPI_GPU_PROCESS_GROUP" not in env
    env["STRUCTPPI_GPU_PROCESS_GROUP"] = "1"
    with subprocess.Popen(command, env=env, start_new_session=owns_group, **kwargs) as child:
        sample = active_sample.get()
        try:
            while not cancelled.is_set():
                try:
                    return subprocess.CompletedProcess(command, child.wait(timeout=0.15))
                except subprocess.TimeoutExpired:
                    if sample:
                        sample.poll(child.pid)
            raise KeyboardInterrupt
        except BaseException:
            def stop(sig):
                try:
                    if owns_group:
                        os.killpg(child.pid, sig)
                    else:
                        child.send_signal(sig)
                except ProcessLookupError:
                    pass
            stop(signal.SIGTERM)
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            stop(signal.SIGKILL)
            raise


def dispatch(groups, items, execute, on_start=None, *, choose=None):
    """Yield completions on the caller thread, with at most one active call per group."""
    items = iter(items)
    cancelled = Event()
    if len(groups) == 1:
        for item in items:
            if on_start:
                on_start(item, groups[0])
            yield execute(item, groups[0], cancelled)
        return
    with ThreadPoolExecutor(len(groups)) as pool:
        running = {}
        idle = list(groups)
        pending = list(items) if choose else None
        try:
            while True:
                while idle:
                    if choose:
                        choice = choose(idle, pending)
                        if choice is None:
                            break
                        i, group = choice
                        item = pending.pop(i)
                    else:
                        group = idle[0]
                        item = next(items, None)
                        if item is None:
                            break
                    idle.remove(group)
                    if on_start:
                        on_start(item, group)
                    running[pool.submit(execute, item, group, cancelled)] = group
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    idle.append(running.pop(future))
                    yield future.result()
        finally:
            cancelled.set()
