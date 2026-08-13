"""The gate that decides whether this protocol measures anything.

Before spending a single training run on real data, prove that the chimera metric can SEE
mode mixing when mode mixing is present by construction. Session 5 shipped a finding that
held-out perplexity was structurally unable to test a masking policy; the same trap is
live here, so it gets a positive control rather than an assurance.

The construction. Take one context whose true continuation distribution is

    cat 0.40    dot 0.35    cog 0.25

and read off the per-position marginals:

    pos 0   c = 0.40 + 0.25 = 0.65   d = 0.35            -> argmax 'c'
    pos 1   a = 0.40                 o = 0.35 + 0.25 = 0.60 -> argmax 'o'
    pos 2   t = 0.40 + 0.35 = 0.75   g = 0.25            -> argmax 't'

A head that models each position independently and gets every marginal EXACTLY RIGHT will
emit "cot" -- which is none of the three candidates. The failure is not approximation
error. It is what conditional independence *is*. A perfectly trained independent head
emits a token that never occurs in the data.

No transformer is involved: the heads are trained directly off a fixed context vector, so
nothing but the head factorisation can explain the result. If the metric cannot separate
these two heads here, it will not separate them on real data, and the protocol stops.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kron import spec
from kron.heads import ARByteHead, ByteGridHead

# (label, {word: probability}). Ambiguity rises down the list.
CONTEXTS = [
    ("deterministic", {"cat": 1.00}),
    ("near_certain",  {"cat": 0.95, "dog": 0.05}),
    ("mild",          {"cat": 0.70, "dot": 0.20, "cog": 0.10}),
    ("ambiguous",     {"cat": 0.40, "dot": 0.35, "cog": 0.25}),
    ("balanced",      {"cat": 0.34, "dot": 0.33, "cog": 0.33}),
]
WORD_LEN = 3


def _encode(word, pos_dim):
    b = torch.full((pos_dim,), spec.NONE_CLASS, dtype=torch.long)
    for i, ch in enumerate(word.encode()):
        b[i] = ch
    return b


def classify(emitted, candidates, pos_dim):
    """exact | chimera | hallucination.

    chimera      -- every position's byte is legal AT THAT POSITION for some candidate,
                    but the assembled string is no candidate. A recombination.
    hallucination -- some position's byte is legal for no candidate at all. Ordinary
                    undertraining, and a different mechanism entirely.

    Separating these is the whole point: both depress top-1 accuracy identically, and
    only the first is evidence of conditional independence.
    """
    s = "".join(chr(c) for c in emitted[:WORD_LEN])
    if s in candidates:
        return "exact"
    for i, ch in enumerate(s):
        if not any(len(c) > i and c[i] == ch for c in candidates):
            return "hallucination"
    return "chimera"


def train_head(head, ctx_vec, dist, pos_dim, steps=3000, batch=256, lr=3e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    words = list(dist)
    probs = torch.tensor([dist[w] for w in words])
    targets = torch.stack([_encode(w, pos_dim) for w in words])
    lengths = torch.full((len(words),), WORD_LEN, dtype=torch.long)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    head.train()
    for _ in range(steps):
        pick = torch.multinomial(probs, batch, replacement=True, generator=g)
        h = ctx_vec.expand(batch, -1)
        nats, _ = head.nats(h, None, targets[pick], lengths[pick])
        loss = nats.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
    head.eval()
    return float(loss.detach())


def main():
    torch.manual_seed(1234)
    pos_dim, d_model = 8, 64
    results = []

    for label, dist in CONTEXTS:
        ctx = torch.randn(1, d_model) * 0.5
        row = {"context": label, "candidates": dist,
               "entropy_nats": round(float(-sum(p * torch.log(torch.tensor(p))
                                                for p in dist.values())), 4)}
        for name, head in (
            ("H1_independent", ByteGridHead(d_model, pos_dim=pos_dim)),
            ("H2_autoregressive", ARByteHead(d_model, pos_dim=pos_dim, d_small=64)),
        ):
            final = train_head(head, ctx, dist, pos_dim, seed=hash(label) % 10_000)
            with torch.no_grad():
                emitted, _ = head.decode_bytes(ctx)
            emitted = emitted[0].tolist()
            verdict = classify(emitted, dist, pos_dim)
            word = "".join(chr(c) for c in emitted[:WORD_LEN])
            row[name] = {"emits": word, "verdict": verdict, "final_nats": round(final, 4)}
        results.append(row)
        print(f"{label:14s} H(dist)={row['entropy_nats']:.3f}  "
              f"H1 -> {row['H1_independent']['emits']:5s} "
              f"({row['H1_independent']['verdict']:13s})   "
              f"H2 -> {row['H2_autoregressive']['emits']:5s} "
              f"({row['H2_autoregressive']['verdict']})")

    amb = [r for r in results if r["context"] in ("ambiguous", "balanced")]
    det = [r for r in results if r["context"] in ("deterministic", "near_certain")]
    h1_chimera_amb = sum(r["H1_independent"]["verdict"] == "chimera" for r in amb)
    h2_chimera_amb = sum(r["H2_autoregressive"]["verdict"] == "chimera" for r in amb)
    h1_chimera_det = sum(r["H1_independent"]["verdict"] == "chimera" for r in det)

    report = {
        "design": "independent per-position argmax provably emits a non-candidate",
        "word_len": WORD_LEN, "pos_dim": pos_dim, "d_model": d_model,
        "results": results,
        "h1_chimeras_in_ambiguous": h1_chimera_amb,
        "h2_chimeras_in_ambiguous": h2_chimera_amb,
        "h1_chimeras_in_deterministic": h1_chimera_det,
        "n_ambiguous": len(amb), "n_deterministic": len(det),
    }
    # The metric is only usable if it fires where mode mixing exists and stays silent
    # where it does not. Both halves matter: a metric that fires everywhere is useless.
    report["gate_pass"] = bool(h1_chimera_amb > h2_chimera_amb and h1_chimera_det == 0)

    os.makedirs(spec.OUTPUT, exist_ok=True)
    path = os.path.join(spec.OUTPUT, "positive_control.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"\nchimeras in ambiguous contexts:  H1 {h1_chimera_amb}/{len(amb)}   "
          f"H2 {h2_chimera_amb}/{len(amb)}")
    print(f"chimeras in near-deterministic:  H1 {h1_chimera_det}/{len(det)}")
    print(f"GATE: {'PASS' if report['gate_pass'] else 'FAIL'} -- the metric "
          f"{'can' if report['gate_pass'] else 'CANNOT'} see mode mixing")
    print(f"wrote {path}")
    return 0 if report["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
