"""Evaluation: bits per byte, and the decode diagnostics that bits per byte cannot see.

Two layers, and the separation between them is the methodological core of this assignment.

LAYER 1 -- bits per byte. The only currency in which a 32,768-way softmax and a 32x256
byte grid can be compared at all, because they do not share an output space and so
nats-per-token is not even defined between them. Tiling and byte denominator are lifted
from Session 5's eval_bpb unchanged so the numbers stay comparable across sessions.

LAYER 2 -- free-running decode diagnostics. Bits per byte is computed under TEACHER
FORCING: every byte position is scored against the ground-truth previous byte. A head that
correctly assigns p=0.5 to "cat" and p=0.5 to "dog" scores identically whether it factors
independently or autoregressively, because teacher forcing hands it the right previous
byte either way. So teacher-forced loss is structurally blind to mode mixing, and reporting
"same bits/byte, therefore the head swap is free" would be measuring the wrong thing --
the same trap Session 5 hit when held-out perplexity could not see a masking policy.

Mode mixing only exists in the JOINT decode, so it is only visible when the model has to
commit to its own bytes. That is what decode_diagnostics does.
"""
import math
import os
import sys

import numpy as np
import torch

from . import spec

sys.path.insert(0, spec.S5_SRC)


def expected_initial_nats(head_kind, vocab_size, mean_clamped_len,
                          byte_classes=spec.BYTE_CLASSES):
    """L0 gate. A head at init should sit at the entropy of a uniform guess.

    vsoftmax: ln(V). Byte grid: E[L] * ln(257), because the head emits one uniform
    257-way guess per real byte position and the nats SUM. Getting this wrong is how a
    broken head hides -- the loss looks 'roughly fine' at a glance.
    """
    if head_kind == "vsoftmax":
        return math.log(vocab_size)
    return mean_clamped_len * math.log(byte_classes)


@torch.no_grad()
def eval_bpb(model, data, lanes=None, max_blocks=None, batch=8):
    """Per-lane held-out bits/byte. Tiling and denominator match Session 5 exactly."""
    model.eval()
    T = data.seq_len
    dev = next(model.parameters()).device
    out = {}
    for l in (lanes or data.lanes):
        arr = np.asarray(data.eval[l])
        nb = (len(arr) - 1) // T
        total_blocks = nb
        if max_blocks:
            nb = min(nb, max_blocks)
        mk = np.asarray(data.emask[l]) if l in data.emask else None
        nats = ntok = 0.0
        for s in range(0, nb, batch):
            e = min(s + batch, nb)
            n = e - s
            xb = np.empty((n, T), dtype=np.int64)
            yb = np.empty((n, T), dtype=np.int64)
            mb = np.ones((n, T), dtype=np.float32)
            for i in range(n):
                o = (s + i) * T
                xb[i] = arr[o:o + T].astype(np.int64)
                yb[i] = arr[o + 1:o + T + 1].astype(np.int64)
                if mk is not None:
                    mb[i] = mk[o + 1:o + T + 1].astype(np.float32)
            x = torch.from_numpy(xb).to(dev)
            y = torch.from_numpy(yb).to(dev)
            m = torch.from_numpy(mb).to(dev).reshape(-1)
            per_tok, _ = model.nats(x, y)
            nats += float((per_tok * m).sum())
            ntok += float(m.sum())
        frac = 1.0
        if mk is not None:
            frac = float(mk[1:1 + nb * T].mean()) or 1.0
        denom = data.eval_bytes[l] * (nb / max(1, total_blocks)) * frac
        out[l] = dict(bpb=nats / math.log(2) / max(1.0, denom),
                      nll_per_token=nats / max(1.0, ntok),
                      tokens=int(ntok), bytes=round(denom, 1), blocks=int(nb))
    model.train()
    return out


def _byte_string(bb, lb, tid):
    L = int(lb[tid])
    return bytes(bb[tid, :L].tolist())


@torch.no_grad()
def decode_diagnostics(model, oracle, data, byte_buffer, length_buffer, lanes=None,
                       max_blocks=8, batch=4, topk=5, deciles=spec.AMBIGUITY_DECILES):
    """Free-running decode, classified against the oracle's candidate set.

    For each position the oracle (arm A, a plain softmax) supplies:
      - its own top-1 probability, which is our ambiguity coordinate; and
      - its top-k token ids, which form the locally-plausible candidate set.

    The model's self-decoded bytes are then classified:
      exact         emitted bytes are the true next token's bytes
      clean_miss    they are some OTHER candidate's bytes -- an ordinary error that a
                    plain softmax makes too, so it is NOT evidence of the pathology
      chimera       every byte is legal at its position for some candidate, but the
                    assembled string is no candidate. A recombination across modes.
      hallucination some byte is legal for no candidate. Undertraining, not mode mixing.

    chimera and hallucination depress top-1 identically. Only their RATIO distinguishes
    the two mechanisms, which is why the split is the measurement and accuracy is not.
    """
    model.eval()
    oracle.eval()
    T = data.seq_len
    dev = next(model.parameters()).device
    bb_c, lb_c = byte_buffer.cpu(), length_buffer.cpu()
    out = {}

    for l in (lanes or data.lanes):
        arr = np.asarray(data.eval[l])
        nb = min((len(arr) - 1) // T, max_blocks)
        # Collect first, bucket after. Deciles are QUANTILES of the oracle's own top-1
        # distribution, not fixed bins on [0,1]: an undertrained oracle is never confident
        # in absolute terms, so fixed bins pile every position into bucket 0 and leave the
        # confident end empty -- which silently destroys the one comparison C1 rests on.
        recs = []
        for s in range(0, nb, batch):
            e = min(s + batch, nb)
            n = e - s
            xb = np.empty((n, T), dtype=np.int64)
            yb = np.empty((n, T), dtype=np.int64)
            for i in range(n):
                o = (s + i) * T
                xb[i] = arr[o:o + T].astype(np.int64)
                yb[i] = arr[o + 1:o + T + 1].astype(np.int64)
            x = torch.from_numpy(xb).to(dev)
            y = torch.from_numpy(yb).to(dev)

            olog = oracle.head.logits_for_oracle(
                oracle.hidden(x).reshape(-1, oracle.cfg.d_model))
            oprob = torch.softmax(olog.float(), dim=-1)
            top_p, top_i = oprob.topk(topk, dim=-1)

            h = model.hidden(x).reshape(-1, model.cfg.d_model)
            if model.head.kind == "vsoftmax":
                pred_ids = model.head.decode_ids(h).cpu()
                emitted = [_byte_string(bb_c, lb_c, int(t)) for t in pred_ids]
                gini = torch.zeros(h.shape[0])
            else:
                eb, el = model.head.decode_bytes(h)
                eb, el = eb.cpu(), el.cpu()
                emitted = [bytes(eb[i, :int(el[i])].tolist()) for i in range(eb.shape[0])]
                # Per-position entropy needs per-position logits, which only the discrete
                # heads have. The latent head regresses a code vector and has no
                # categorical distribution per byte slot at all, so its Gini is undefined
                # rather than zero -- reporting 0 would put it at the "perfectly uniform"
                # end of a scale it is not on.
                if model.head.kind == "grid":
                    lg = model.head.logits(h)
                elif model.head.kind == "grid_ar":
                    lg = model.head._body(
                        model.head._shift(model.targets_for(y)[0]), h)
                else:
                    lg = None
                if lg is None:
                    gini = torch.full((h.shape[0],), float("nan"))
                else:
                    pr = torch.softmax(lg.float(), dim=-1)
                    ent = -(pr * pr.clamp_min(1e-9).log()).sum(-1)      # (N, P)
                    gini = _gini(ent).cpu()

            tp = top_p[:, 0].cpu()
            ti = top_i.cpu()
            yf = y.reshape(-1).cpu()
            for j in range(len(emitted)):
                truth = _byte_string(bb_c, lb_c, int(yf[j]))
                cands = [_byte_string(bb_c, lb_c, int(t)) for t in ti[j]]
                if truth not in cands:
                    cands.append(truth)
                got = emitted[j]
                try:
                    got.decode("utf-8")
                    wf = 1
                except UnicodeDecodeError:
                    wf = 0
                if got == truth:
                    verdict = "exact"
                elif got in cands:
                    verdict = "clean_miss"
                elif len(got) and all(any(len(c) > k and c[k] == ch for c in cands)
                                      for k, ch in enumerate(got)):
                    verdict = "chimera"
                else:
                    verdict = "hallucination"
                recs.append((float(tp[j]), verdict, wf, float(gini[j])))

        out[l] = _bucket_by_quantile(recs, deciles)
    model.train()
    return out


def _bucket_by_quantile(recs, deciles):
    """Split records into equal-count buckets ordered by oracle confidence."""
    recs.sort(key=lambda r: r[0])
    n = len(recs)
    buckets = []
    for d in range(deciles):
        lo, hi = n * d // deciles, n * (d + 1) // deciles
        sel = recs[lo:hi]
        b = dict(n=len(sel), exact=0, clean_miss=0, chimera=0, hallucination=0,
                 wellformed=0, gini=0.0,
                 conf_lo=round(sel[0][0], 4) if sel else 0.0,
                 conf_hi=round(sel[-1][0], 4) if sel else 0.0)
        for _, verdict, wf, g in sel:
            b[verdict] += 1
            b["wellformed"] += wf
            b["gini"] += g
        if sel:
            b["gini"] = round(b["gini"] / len(sel), 4)
        buckets.append(b)
    return buckets


def _gini(x):
    """Gini of each row. Mode mixing concentrates entropy at a few fork positions (high
    Gini); undertraining spreads it (low Gini). Oracle-free, so it cross-checks the
    chimera rate rather than restating it."""
    s, _ = x.sort(dim=-1)
    n = s.shape[-1]
    idx = torch.arange(1, n + 1, device=x.device, dtype=s.dtype)
    tot = s.sum(-1).clamp_min(1e-9)
    return (2 * (idx * s).sum(-1) / (n * tot)) - (n + 1) / n


def aggregate(buckets, lo_hi=(0, 2), hi_hi=(8, 10)):
    """Collapse deciles into the two ends C1 is stated over.

    C1 predicts the chimera gap concentrates in LOW-confidence deciles and vanishes in
    HIGH-confidence ones. A uniform gap across all deciles refutes it -- that would mean
    the autoregressive head is simply a better local speller, which is a different and
    much less interesting mechanism.
    """
    def roll(rng):
        sel = buckets[rng[0]:rng[1]]
        n = sum(b["n"] for b in sel)
        if not n:
            return dict(n=0)
        d = dict(n=n, conf_lo=min(b["conf_lo"] for b in sel),
                 conf_hi=max(b["conf_hi"] for b in sel))
        for k in ("exact", "clean_miss", "chimera", "hallucination", "wellformed"):
            d[k + "_bp"] = round(10000 * sum(b[k] for b in sel) / n)
        d["gini"] = round(sum(b["gini"] * b["n"] for b in sel) / n, 4)
        return d
    return {"ambiguous": roll(lo_hi), "confident": roll(hi_hi),
            "all": roll((0, len(buckets)))}
