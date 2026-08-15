"""Run the whole protocol on the box, distributing jobs across GPUs.

Two stages, because they answer different questions:

  small  round 1: 8 arms at 11.6M + 3-seed noise bands on A/D/E.
  large  round 1: the 4 headline arms at ~124M.
  r1/r2  round 2: the same 4 arms (A/D/E/Dt) at 11.6M and 30.0M trunk, on the SAME token
         count. Equal tokens is the whole design -- round 1 moved scale and token budget
         together and could attribute its result to neither, so the rungs here differ in
         exactly one thing.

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


def jobs_for(stage, small_tokens, large_tokens, noise_tokens, rung_tokens=None):
    js = []
    # Round 2. One arm per GPU; the wall clock is the slowest arm, not the sum, so the
    # fourth slot is free and Dt rides along for nothing.
    # Both rungs use the SAME batch size. The design claim is that the rungs differ in
    # exactly one thing -- parameter count -- and a different batch size is a second
    # difference, changing the number of optimizer steps and the noise scale of every
    # gradient. It also costs throughput at these sizes, where kernels are small enough
    # that launch overhead dominates. 32 x 512 x 32768 fp32 logits is 2.1 GB for arm A,
    # comfortable on a 23 GB A10G.
    for st, scale, batch in (("r1", "local", 32), ("r2", "mid", 32)):
        if stage in (st, "round2"):
            for a in spec.GPU_ARMS:
                js.append(dict(name=f"{st}_{a}", arms=a, scale=scale,
                               tokens=rung_tokens, seeds="1234", batch=batch))
    if stage in ("r1", "r2", "round2"):
        return js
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


def already(name):
    """Is this job finished, or in flight right now?

    Long r2 arms get started by hand on cards that fall idle at the r1 barrier -- the
    arms are independent models, so nothing requires r2_E to wait for r1_E. By the time
    `--stage r2` runs, some of its jobs are therefore done or running, and without this
    check the stage launches a SECOND copy on another card: double the work, two
    processes racing on one output file.

    Two things this got wrong the first time, both of which caused a real duplicate
    launch on a paid box:

      1. `--` MUST precede the pattern. Without it pgrep parses a pattern beginning with
         `--` as an option, finds nothing, prints nothing, exits non-zero -- and the
         "already running" check silently answers no. This is the bug that let
         `--stage r2` start a second copy of two arms that were already training.
      2. The pattern is anchored with $ because --out is the last argument and
         `--out r2_D` is a PREFIX of `--out r2_Dt`. Unanchored, starting Dt makes D look
         like it is already running and silently skips it.
    """
    if os.path.exists(os.path.join(ROOT, "output", f"{name}.json")):
        return "done"
    try:
        if subprocess.run(["pgrep", "-f", "--", f"--out {name}$"],
                          capture_output=True, text=True).stdout.strip():
            return "running"
    except Exception:
        pass
    return None


def run(job, gpu, logdir):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = os.path.join(logdir, f"{job['name']}.log")
    cmd = [sys.executable, TRAIN, "--arms", job["arms"], "--scale", job["scale"],
           "--device", job.get("device", "cuda"), "--tokens", str(job["tokens"]),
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
    ap.add_argument("--stage", default="all",
                    choices=["small", "large", "all", "r1", "r2", "round2"])
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--device", default="cuda",
                    help="cpu/mps let the exact box code path be rehearsed for free")
    # Work sharding across independent boxes. The arms were already independent
    # processes, so spreading them over N single-GPU instances is the same computation
    # as N GPUs in one box -- it just survives a capacity shortage on large instances.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--small-tokens", type=int, default=40_000_000)
    ap.add_argument("--noise-tokens", type=int, default=20_000_000)
    ap.add_argument("--large-tokens", type=int, default=390_000_000)
    ap.add_argument("--rung-tokens", type=int, default=None,
                    help="round 2: tokens per arm, IDENTICAL at both rungs")
    args = ap.parse_args()

    import torch
    n_gpu = args.gpus or max(1, torch.cuda.device_count()
                             if args.device == "cuda" else 1)
    logdir = os.path.join(ROOT, "output", "logs")
    os.makedirs(logdir, exist_ok=True)

    if args.stage in ("r1", "r2", "round2") and not args.rung_tokens:
        raise SystemExit("--rung-tokens is required for round-2 stages; it comes from "
                         "tools/hunt.py's budget plan, not from a default here")
    js = jobs_for(args.stage, args.small_tokens, args.large_tokens, args.noise_tokens,
                  args.rung_tokens)
    if args.nshards > 1:
        # Arm A is the oracle for every decode diagnostic, so every shard needs its own
        # copy of it. Cheap, and it removes a cross-instance dependency that would
        # otherwise make the analysis pass depend on which box finished first.
        allj = js
        js = [j for i, j in enumerate(allj) if i % args.nshards == args.shard]
        for j in allj:
            if j["name"].endswith("_A") and j not in js:
                js.insert(0, j)
    for j in js:
        j["device"] = args.device
    skipped = {j["name"]: already(j["name"]) for j in js}
    skipped = {k: v for k, v in skipped.items() if v}
    for k, v in sorted(skipped.items()):
        print(f"  skipping {k}: already {v}", flush=True)
    js = [j for j in js if j["name"] not in skipped]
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
