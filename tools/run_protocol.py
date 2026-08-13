"""Run the whole protocol on the box, distributing jobs across GPUs.

Two stages, because they answer different questions:

  small  8 arms at 11.6M + 3-seed noise bands on A/D/E. This is the full 2x2 factorial
         and every de-confounding control. Cheap, so nothing gets cut.
  large  the 4 headline arms at ~124M, one per GPU -- deliberately matched to the ~121M
         scale at which the instructor reports being stuck, which is the only reason this
         is worth paying for.

Jobs are independent processes pinned to one GPU each with CUDA_VISIBLE_DEVICES. No DDP,
no gradient synchronisation, nothing to get subtly wrong. Session 6 left a 4-rank config
that silently ran on one device; this shape cannot have that bug because the arms are not
one model.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kron import spec  # noqa: E402

TRAIN = os.path.join(ROOT, "src", "kron", "train_kron.py")


def jobs_for(stage, small_tokens, large_tokens, noise_tokens):
    js = []
    if stage in ("small", "all"):
        for a in [x.key for x in spec.ARMS]:
            js.append(dict(name=f"small_{a}", arms=a, scale="local",
                           tokens=small_tokens, seeds="1234", batch=32))
        for a in spec.NOISE_ARMS:
            js.append(dict(name=f"noise_{a}", arms=a, scale="local",
                           tokens=noise_tokens, seeds="1234,5678,9012", batch=32))
    if stage in ("large", "all"):
        for a in spec.GPU_ARMS:
            js.append(dict(name=f"large_{a}", arms=a, scale="gpu",
                           tokens=large_tokens, seeds="1234", batch=8))
    return js


def run(job, gpu, logdir):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = os.path.join(logdir, f"{job['name']}.log")
    cmd = [sys.executable, TRAIN, "--arms", job["arms"], "--scale", job["scale"],
           "--device", "cuda", "--tokens", str(job["tokens"]),
           "--seeds", job["seeds"], "--batch-size", str(job["batch"]),
           "--eval-blocks", "24", "--out", job["name"]]
    t0 = time.time()
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    return dict(job=job["name"], gpu=gpu, rc=rc, secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["small", "large", "all"])
    ap.add_argument("--gpus", type=int, default=None)
    # Work sharding across independent boxes. The arms were already independent
    # processes, so spreading them over N single-GPU instances is the same computation
    # as N GPUs in one box -- it just survives a capacity shortage on large instances.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--small-tokens", type=int, default=40_000_000)
    ap.add_argument("--noise-tokens", type=int, default=20_000_000)
    ap.add_argument("--large-tokens", type=int, default=390_000_000)
    args = ap.parse_args()

    import torch
    n_gpu = args.gpus or max(1, torch.cuda.device_count())
    logdir = os.path.join(ROOT, "output", "logs")
    os.makedirs(logdir, exist_ok=True)

    js = jobs_for(args.stage, args.small_tokens, args.large_tokens, args.noise_tokens)
    if args.nshards > 1:
        # Arm A is the oracle for every decode diagnostic, so every shard needs its own
        # copy of it. Cheap, and it removes a cross-instance dependency that would
        # otherwise make the analysis pass depend on which box finished first.
        allj = js
        js = [j for i, j in enumerate(allj) if i % args.nshards == args.shard]
        for j in allj:
            if j["name"].endswith("_A") and j not in js:
                js.insert(0, j)
    print(f"{len(js)} jobs (shard {args.shard}/{args.nshards}) across {n_gpu} GPUs",
          flush=True)
    q = queue.Queue()
    for j in js:
        q.put(j)
    results, lock = [], threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            print(f"  gpu{gpu} <- {j['name']}", flush=True)
            r = run(j, gpu, logdir)
            with lock:
                results.append(r)
            print(f"  gpu{gpu} -> {j['name']} rc={r['rc']} {r['secs']}s", flush=True)

    ts = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    summary = dict(stage=args.stage, n_gpu=n_gpu, wall_secs=round(time.time() - t0, 1),
                   results=sorted(results, key=lambda r: r["job"]),
                   failed=[r["job"] for r in results if r["rc"] != 0])
    with open(os.path.join(ROOT, "output", f"protocol_{args.stage}.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"done in {summary['wall_secs']}s; failed={summary['failed']}", flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
