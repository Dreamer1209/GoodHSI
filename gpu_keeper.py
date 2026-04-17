"""
gpu_keeper.py — 保持指定 GPU 的利用率在 ~50%.

每块 GPU 起一个子进程, 循环做 matmul + sleep 控制占用率.
通过 CTRL+C 或 kill 可优雅退出.
"""

import argparse
import os
import signal
import sys
import time
import multiprocessing as mp

import torch


def worker(gpu_id: int, target_util: float, matrix_size: int, stop_file: str):
    """在单 GPU 上做交替 compute + sleep 来维持目标占用率."""
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")

    # 适中矩阵 (单次 ~几百 ms GPU 时间) — 通过 duty cycle 控制利用率
    a = torch.randn(matrix_size, matrix_size, device=dev, dtype=torch.float32)
    b = torch.randn(matrix_size, matrix_size, device=dev, dtype=torch.float32)

    # 预热
    _ = (a @ b)
    torch.cuda.synchronize(dev)

    # 测单次时间
    n_iters = 8
    t0 = time.time()
    for _ in range(n_iters):
        _ = (a @ b)
    torch.cuda.synchronize(dev)
    iter_s = (time.time() - t0) / n_iters

    # 目标: busy_t / (busy_t + idle_t) = target_util
    # idle_t = busy_t * (1/target_util - 1)
    busy_s = iter_s * n_iters  # 一个批次的 busy time
    idle_s = busy_s * (1.0 / target_util - 1.0)

    print(f"[GPU {gpu_id}] iter={iter_s*1000:.1f}ms  busy={busy_s:.2f}s  "
          f"idle={idle_s:.2f}s  target_util={target_util*100:.0f}%", flush=True)

    # 主循环
    while True:
        if os.path.exists(stop_file):
            print(f"[GPU {gpu_id}] stop signal received, exiting.", flush=True)
            return
        t0 = time.time()
        for _ in range(n_iters):
            _ = (a @ b)
        torch.cuda.synchronize(dev)
        actual_busy = time.time() - t0
        sleep_s = max(0.0, actual_busy * (1.0 / target_util - 1.0))
        time.sleep(sleep_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7",
                    help="comma-separated GPU ids")
    ap.add_argument("--util", type=float, default=0.50,
                    help="target GPU utilization (0-1)")
    ap.add_argument("--matrix-size", type=int, default=4096,
                    help="matmul size (larger = longer busy slots)")
    ap.add_argument("--stop-file", type=str, default="/tmp/gpu_keeper.stop",
                    help="touching this file will stop all workers")
    args = ap.parse_args()

    gpu_ids = [int(g) for g in args.gpus.split(",") if g.strip()]
    assert all(0 <= g < torch.cuda.device_count() for g in gpu_ids), \
        f"Invalid GPU ids: {gpu_ids}"

    if os.path.exists(args.stop_file):
        os.remove(args.stop_file)

    print(f"[gpu_keeper] launching {len(gpu_ids)} workers on GPUs {gpu_ids} "
          f"@ {args.util*100:.0f}% util", flush=True)
    print(f"[gpu_keeper] stop by: touch {args.stop_file}", flush=True)

    ctx = mp.get_context("spawn")
    procs = []
    for g in gpu_ids:
        p = ctx.Process(
            target=worker,
            args=(g, args.util, args.matrix_size, args.stop_file),
            daemon=False,
        )
        p.start()
        procs.append(p)

    # 主进程等所有 worker 退出 (stop_file 触发)
    def _sigterm(*_):
        print("[gpu_keeper] SIGTERM received, writing stop file.", flush=True)
        with open(args.stop_file, "w") as f:
            f.write("stop")
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)

    try:
        for p in procs:
            p.join()
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()


if __name__ == "__main__":
    main()
