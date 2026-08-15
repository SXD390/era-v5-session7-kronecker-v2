"""Gates that run on the box before the long run, in the order that fails cheapest.

Every one of these exists because of a specific way this could waste two hours of paid
compute:

  1 devices     -- 4 GPUs actually visible, not 1.
  2 bf16        -- Session 6 shipped a bug where apply_rope returned fp32 under bf16 and
                   scaled_dot_product_attention rejected the mixed dtype. It was invisible
                   on CPU and fatal on GPU. The codec does its own fp32 mean/std, so it is
                   the same shape of bug waiting to happen.
  3 L0          -- each head starts at its uniform-guess entropy. A head that starts
                   somewhere else is broken in a way that trains to a plausible-looking
                   but meaningless number.
  4 throughput  -- measure, re-cost, and abort if reality is more than 2x the estimate.
                   Better to lose five minutes than ninety.
  5 corpus      -- the synced corpus holds the token count the ledger planned. A partial
                   s3 sync leaves a directory that exists and lanes that are short, and
                   round 2's entire premise is that no lane repeats. Training on a
                   truncated corpus would quietly reintroduce the repetition the ledger
                   exists to forbid.
"""
import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402
from kron import model as M  # noqa: E402
from kron.embedding import build_byte_tables  # noqa: E402
from kron.heads import scored_positions  # noqa: E402

ABORT_RATIO = 2.0
EXPECT_TOK_S_PER_GPU = 17_000     # MEASURED on A10G, 124M params, bf16, seq 1024
                                  # (~10% MFU -- small model, no compile/flash tuning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    dev = torch.device(args.device)
    ok = True

    print(f"[0] corpus: {spec.CORPUS}")
    try:
        import json
        idx = json.load(open(spec.CORPUS_INDEX))
        short = []
        for lane, rec in idx["lanes"].items():
            n = os.path.getsize(os.path.join(spec.CORPUS,
                                             f"{lane}.train.bin")) // 2
            if n != rec["train_tokens"]:
                short.append(f"{lane} {n:,}/{rec['train_tokens']:,}")
        total = sum(r["train_tokens"] for r in idx["lanes"].values())
        print(f"    {total:,} train tokens across {len(idx['lanes'])} lanes")
        if short:
            print(f"    SHORT: {', '.join(short)}")
            ok = False
    except Exception as e:
        print(f"    corpus unreadable: {type(e).__name__}: {e}")
        ok = False

    n_dev = torch.cuda.device_count() if dev.type == "cuda" else 1
    print(f"[1] devices visible: {n_dev}")
    # Guard the name lookup on the device type, not on the count: the count is forced to
    # 1 for CPU, so an unguarded get_device_name makes the whole gate script
    # unrehearsable off a GPU box -- which is when rehearsing it is worth most.
    for i in range(n_dev if dev.type == "cuda" else 0):
        print(f"    {i}: {torch.cuda.get_device_name(i)}")
    if dev.type == "cuda" and n_dev < 1:
        ok = False

    ms = spec.GPU_MODEL
    bb, lb, tl = build_byte_tables(spec.TOKENIZER, ms.vocab_size, pos_dim=spec.POS_DIM)
    bb, lb, tl = bb.to(dev), lb.to(dev), tl.to(dev)
    B, T = args.batch_size, ms.seq_len
    idx = torch.randint(0, ms.vocab_size, (B, T), device=dev)
    tgt = torch.randint(0, ms.vocab_size, (B, T), device=dev)

    for arm_key in spec.GPU_ARMS:
        arm = spec.ARMS_BY_KEY[arm_key]
        model, cfg = M.build(arm, ms, bb, lb, tl, dev)

        # [2] bf16 forward + backward
        try:
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                loss = model.train_loss(idx, tgt)
            loss.backward()
            model.zero_grad(set_to_none=True)
            bf16 = "PASS"
        except Exception as e:
            bf16, ok = f"FAIL {type(e).__name__}: {e}", False

        # [3] L0
        with torch.no_grad():
            nats, _ = model.nats(idx, tgt)
            obs = float(nats.mean())
        if model.head.kind == "vsoftmax":
            exp = math.log(ms.vocab_size)
        elif model.head.kind == "grid_latent":
            exp = float("nan")
        else:
            _, L = model.targets_for(tgt)
            exp = float(scored_positions(L, model.pos_dim, dev).sum(1).float().mean()
                        ) * math.log(spec.BYTE_CLASSES)
        gap_bp = None if exp != exp else round(10000 * abs(obs - exp) / exp)
        l0 = "n/a" if gap_bp is None else ("PASS" if gap_bp < 1000 else "FAIL")
        if l0 == "FAIL":
            ok = False

        # [4] throughput
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            model.train_loss(idx, tgt).backward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            model.train_loss(idx, tgt).backward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tps = 5 * B * T / (time.time() - t0)

        print(f"[2-4] {arm_key:3s} params={model.num_params():>12,} "
              f"face={model.num_params(True):>11,}  bf16={bf16:4s}  "
              f"L0 obs={obs:8.3f} exp={exp:8.3f} gap={gap_bp}bp {l0:4s}  "
              f"{tps:8.0f} tok/s")
        if tps < EXPECT_TOK_S_PER_GPU / ABORT_RATIO:
            print(f"      ABORT: {tps:.0f} tok/s is more than {ABORT_RATIO}x below "
                  f"the {EXPECT_TOK_S_PER_GPU} estimate -- re-cost before spending")
            ok = False
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print("ALL GATES PASS" if ok else "GATES FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
