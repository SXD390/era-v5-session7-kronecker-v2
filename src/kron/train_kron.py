"""Training one arm. Optimizer, schedule and data sampling are Session 5's, unchanged.

fp32 on MPS, deliberately, matching Session 5: this experiment compares heads at matched
compute, and mixed-precision loss scaling would put an artifact in exactly the per-position
loss the diagnostics read.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kron import evaluate, spec
from kron import model as M
from kron.embedding import build_byte_tables, collision_report

sys.path.insert(0, spec.S5_SRC)
import train as _s5train  # noqa: E402
from train import LaneData, Mixture, device, grad_global_norm, lr_at  # noqa: E402

# LaneData resolves its files off a module-level constant in Session 5's train.py. Point
# it at whichever corpus spec resolved; see spec.CORPUS for why this is not opt-in.
_s5train.PACKED = spec.CORPUS

# An even blend over the eight lanes. The mixture is not the variable under test here --
# Session 5 already measured mixture effects -- so it is held flat and identical across
# arms, which is what makes a head-to-head comparison a comparison of heads.
FLAT = {l: 1.0 for l in ["web", "code", "math", "stem", "reason", "longctx",
                         "indic", "agentic"]}


def l0_gate(model, x, y, m, vocab_size):
    """Expected vs observed initial loss, measured on the batch the model actually saw.

    A byte head at init emits one uniform 257-way guess per REAL byte position and the
    nats sum, so L0 = E[L]*ln(257). E[L] has to be taken over the same distribution the
    loss is: mixture-weighted and loss-mask-weighted. Taking it over one lane, or over
    vocabulary entries rather than token occurrences, gives a materially different number
    and would make a healthy head look broken -- which is exactly what it did on the first
    run of this gate. Fifth denominator correction in this course; they do not stop coming.

    Measured on the byte term alone, excluding the auxiliary length head, because the
    length head has its own entropy (ln 128) and folding it in makes the gate untestable.
    """
    with torch.no_grad():
        nats, _ = model.nats(x, y)
        mf = m.reshape(-1)
        observed = float((nats * mf).sum() / mf.sum().clamp_min(1))
        if model.head.kind == "vsoftmax":
            return observed, math.log(vocab_size), None
        if model.head.kind == "grid_latent":
            return observed, float("nan"), None       # Gaussian nats: no uniform prior
        from kron.heads import scored_positions
        _, tl = model.targets_for(y)
        # Scored slots per token = the L bytes plus one stop, so the uniform-guess floor
        # is E[#scored]*ln(257). Deriving it from the same mask the loss uses, rather
        # than from E[L] separately, is what keeps the gate honest.
        nsc = scored_positions(tl, model.pos_dim, y.device).sum(dim=1).float()
        mean_scored = float((nsc * mf).sum() / mf.sum().clamp_min(1))
        return observed, mean_scored * math.log(spec.BYTE_CLASSES), mean_scored


def train_arm(arm, *, model_spec, run_spec, data, tables, dev, seed=1234,
              eval_blocks=24, log_every=50, tag="", ckpt_stem=None,
              scale_key="", milestones=(0.25, 0.5, 0.75)):
    bb, lb, tl = tables
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model, cfg = M.build(arm, model_spec, bb, lb, tl, dev)
    mixture = Mixture([(0, FLAT)])
    B, T = run_spec.batch_size, model_spec.seq_len
    steps = max(1, run_spec.tokens // (B * T))

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=run_spec.base_lr, betas=(0.9, 0.95), eps=1e-8)

    hist, seen, t0 = [], 0, time.time()
    l0_observed = l0_expected = mcl = None
    # Milestone checkpoints, so a spot reclaim costs a fraction of an arm rather than the
    # whole thing. Keyed on STEP, not wall-clock: the arms run at different speeds, so
    # only a step-aligned save gives a set of checkpoints that can still be compared to
    # each other. The highest milestone every arm reached is a matched -- if shorter --
    # experiment. Without one of these, an interrupted arm leaves nothing on disk at all
    # and the 120s S3 syncer has nothing to copy.
    marks = sorted({max(1, int(steps * m)) for m in milestones}) if ckpt_stem else []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, run_spec.base_lr)
        w = mixture.at(seen)
        counts = np.random.multinomial(B, w / w.sum())
        xs, ys, ms = [], [], []
        for lane, c in zip(mixture.lanes, counts):
            if c == 0 or lane not in data.lanes:
                continue
            a, b, m = data.draw(lane, int(c), rng)
            xs.append(a); ys.append(b); ms.append(m)
        x = torch.from_numpy(np.concatenate(xs)).to(dev)
        y = torch.from_numpy(np.concatenate(ys)).to(dev)
        m = torch.from_numpy(np.concatenate(ms)).to(dev)

        if step == 0:
            l0_observed, l0_expected, mcl = l0_gate(model, x, y, m,
                                                    model_spec.vocab_size)
        loss = model.train_loss(x, y, loss_mask=m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_global_norm(model, trunk_only=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += x.numel()
        lv = float(loss.detach())
        if marks and step >= marks[0]:
            mk = marks.pop(0)
            try:
                torch.save({"state": model.state_dict(), "arm": arm.key, "seed": seed,
                            "scale": scale_key, "step": step, "steps": steps,
                            "tokens": seen, "partial": True},
                           f"{ckpt_stem}.step{mk}.pt")
            except Exception as e:                 # never let a snapshot kill the run
                print(f"  [{arm.key}{tag}] milestone save failed: {e}", flush=True)
        if step % log_every == 0 or step == steps - 1:
            hist.append(dict(step=step, tokens=seen, loss=round(lv, 5),
                             grad_norm=round(gn, 5)))
            print(f"  [{arm.key}{tag}] {step:5d}/{steps} tok={seen/1e6:6.2f}M "
                  f"loss={lv:9.4f} gn={gn:7.3f} "
                  f"{seen/max(1e-9, time.time()-t0):8.0f} tok/s", flush=True)

    wall = time.time() - t0
    bpb = evaluate.eval_bpb(model, data, max_blocks=eval_blocks)
    # Gate on integers: relative error in basis points, never on a raw float (D23).
    l0_gap_bp = (None if not (l0_expected == l0_expected) else
                 round(10000 * abs(l0_observed - l0_expected) / l0_expected))
    return model, dict(
        arm=arm.key, label=arm.label, seed=seed, tag=tag,
        input_path=arm.input_path, output_head=arm.output_head,
        tied=arm.tied, capacity_matched=arm.capacity_matched,
        tokens=seen, steps=steps, wall_secs=round(wall, 1),
        tok_per_s=round(seen / wall),
        params_total=model.num_params(), params_token_facing=model.num_params(True),
        l0_observed=round(l0_observed, 5),
        l0_expected=(None if l0_expected != l0_expected else round(l0_expected, 5)),
        l0_gap_bp=l0_gap_bp,
        mean_clamped_len=(None if mcl is None else round(mcl, 4)),
        final_loss=round(hist[-1]["loss"], 5),
        corpus=spec.CORPUS, corpus_tokens=int(sum(len(data.train[l]) for l in data.lanes)),
        bpb={k: round(v["bpb"], 6) for k, v in bpb.items()},
        bpb_detail=bpb, history=hist,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A,D,E")
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--seeds", default="1234")
    ap.add_argument("--out", default="smoke")
    ap.add_argument("--eval-blocks", type=int, default=24)
    ap.add_argument("--device", default=None)
    ap.add_argument("--scale", default="local", choices=list(spec.SCALES))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    dev = torch.device(args.device) if args.device else device()
    ms = spec.SCALES[args.scale]
    data = LaneData(ms.seq_len)
    bb, lb, tl = build_byte_tables(spec.TOKENIZER, ms.vocab_size, pos_dim=spec.POS_DIM)
    coll = collision_report(bb, lb, tl)
    tables = (bb.to(dev), lb.to(dev), tl.to(dev))
    print(f"device={dev}  lanes={data.lanes}")
    print(f"collision gate: {coll['n_tokens_colliding']} tokens "
          f"({coll['rate_bp']}bp), {coll['degenerate_share_bp']}bp degenerate")

    runs, models = [], []
    for key in args.arms.split(","):
        arm = spec.ARMS_BY_KEY[key]
        for seed in [int(s) for s in args.seeds.split(",")]:
            rs = spec.RunSpec(tokens=args.tokens, batch_size=args.batch_size,
                              seq_len=ms.seq_len, base_lr=3e-3)
            ckdir = os.path.join(spec.OUTPUT, "ckpt")
            os.makedirs(ckdir, exist_ok=True)
            mdl, rec = train_arm(arm, model_spec=ms, run_spec=rs, data=data,
                                 tables=tables, dev=dev, seed=seed,
                                 eval_blocks=args.eval_blocks,
                                 ckpt_stem=os.path.join(
                                     ckdir, f"{args.out}_{arm.key}_{seed}"),
                                 scale_key=args.scale,
                                 tag=f"s{seed}" if len(args.seeds.split(",")) > 1 else "")
            runs.append(rec)
            models.append(mdl)
            print(f"  -> {arm.key} L0 obs {rec['l0_observed']} vs exp "
                  f"{rec['l0_expected']} (gap {rec['l0_gap_bp']}bp) "
                  f"E[L]={rec['mean_clamped_len']}")
            print(f"     bpb={rec['bpb']}")

    os.makedirs(spec.OUTPUT, exist_ok=True)
    # Checkpoints so the decode diagnostics can run afterwards: they need arm A as the
    # oracle alongside each other arm, and those are separate processes on separate GPUs.
    ck = os.path.join(spec.OUTPUT, "ckpt")
    os.makedirs(ck, exist_ok=True)
    for mdl, rec in zip(models, runs):
        torch.save({"state": mdl.state_dict(), "arm": rec["arm"], "seed": rec["seed"],
                    "scale": args.scale},
                   os.path.join(ck, f"{args.out}_{rec['arm']}_{rec['seed']}.pt"))
    path = os.path.join(spec.OUTPUT, f"{args.out}.json")
    with open(path, "w") as f:
        json.dump({"collisions": coll, "device": str(dev), "runs": runs},
                  f, indent=2, sort_keys=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
