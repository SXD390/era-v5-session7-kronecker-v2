"""Adjudicate the claims from the artifacts on disk. Runs on the box after training.

Loads every checkpoint, runs the free-running decode diagnostics with arm A as oracle,
computes noise bands from the seed replicates, and writes the verdicts.

The C1 rule is deliberately hard to satisfy, and all three parts have to hold:
  (a) the D-E chimera gap in the AMBIGUOUS band exceeds that band's own seed noise;
  (b) the same gap in the CONFIDENT band does NOT;
  (c) the pattern replicates in at least two lanes.
(b) is the part that matters most. A uniform gap across confidence bands would mean the
autoregressive head is simply a better local speller -- true, but a different and much
less interesting mechanism than the one C1 names.
"""
import glob
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from kron import evaluate, spec  # noqa: E402
from kron import model as M  # noqa: E402
from kron.embedding import build_byte_tables  # noqa: E402

sys.path.insert(0, spec.S5_SRC)
import train as _s5train  # noqa: E402
from train import LaneData  # noqa: E402

_s5train.PACKED = spec.CORPUS      # must match what training read; see spec.CORPUS

CK = os.path.join(spec.OUTPUT, "ckpt")


def gather(collected):
    """Merge sharded artifacts from `gpu.py collect` into flat lookups.

    On the boxes each shard writes its own output/ tree, so the same arm can appear on
    several shards -- every shard trains its own copy of arm A as the diagnostics oracle.
    Running the analysis off a collected bundle therefore has to pick ONE checkpoint per
    (arm, scale, seed) rather than silently letting shard ordering decide. Lowest shard
    wins, deterministically.

    This is the path that makes the on-box analysis optional: if the backstop cuts the
    box short, the training is already banked and the adjudication can happen here.
    """
    # Two bundle shapes exist. Round 1 sharded across four boxes, so `collect` produced
    # <root>/shard0/output/...; round 2 is one box and `collect --prefix r2` produces
    # <root>/output/... with no shard level. Handling only the first silently returned
    # zero checkpoints for round 2 -- and an analysis with no checkpoints does not error,
    # it writes a file with no verdict in it, which is the exact failure D31 exists to
    # stop. Detect the shape instead of assuming it, and refuse an empty bundle.
    roots = []
    if os.path.isdir(os.path.join(collected, "output")):
        roots.append(os.path.join(collected, "output"))          # single-run bundle
    for shard in sorted(os.listdir(collected)):
        d = os.path.join(collected, shard, "output")
        if os.path.isdir(d):
            roots.append(d)                                       # sharded bundle
    cks, runs = {}, {}
    for d in roots:
        for f in sorted(glob.glob(os.path.join(d, "ckpt", "*.pt"))):
            cks.setdefault(os.path.basename(f), f)
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            runs.setdefault(os.path.basename(f), []).append(f)
    if not cks:
        raise SystemExit(
            f"no checkpoints found under {collected!r} (looked in {len(roots)} "
            f"output dir(s)). Refusing to write an analysis with nothing in it.")
    return cks, runs


def device():
    """Session 5's device() probes MPS and otherwise returns CPU -- on a CUDA box that
    silently runs the whole diagnostic pass on the processor. Prefer CUDA here."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(path, tables, dev):
    blob = torch.load(path, map_location=dev, weights_only=False)
    ms = spec.SCALES[blob["scale"]]
    m, _ = M.build(spec.ARMS_BY_KEY[blob["arm"]], ms, *tables, dev)
    m.load_state_dict(blob["state"])
    m.eval()
    return m, blob


def load_run(name):
    """A per-arm run record, from output/ or from a collected bundle."""
    cands = (_RUNMAP or {}).get(name) or (
        [os.path.join(spec.OUTPUT, name)]
        if os.path.exists(os.path.join(spec.OUTPUT, name)) else [])
    if not cands:
        return None
    blob = json.load(open(cands[0]))
    runs = blob["runs"] if isinstance(blob, dict) and "runs" in blob else [blob]
    return runs[0] if runs else None


def spread_pct(values):
    """Session 5's e0_noise method, unchanged: 100*(max-min)/mean over seeds. A sanity
    band, not a confidence interval -- three seeds does not buy one."""
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    return round(100 * (max(values) - min(values)) / m, 4) if m else None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-collected", default=None,
                    help="analyse a bundle pulled by gpu.py collect instead of local ckpt/")
    args = ap.parse_args()
    global CK, _CKMAP, _RUNMAP
    _CKMAP = _RUNMAP = None
    if args.from_collected:
        _CKMAP, _RUNMAP = gather(args.from_collected)
        print(f"collected bundle: {len(_CKMAP)} checkpoints, {len(_RUNMAP)} run files")
    dev = device()
    ms = spec.LOCAL_MODEL
    data = LaneData(ms.seq_len)
    bb, lb, tl = build_byte_tables(spec.TOKENIZER, ms.vocab_size, pos_dim=spec.POS_DIM)
    tables = (bb.to(dev), lb.to(dev), tl.to(dev))

    # ---------------------------------------------------------- noise bands
    # Where each band CAME FROM is part of the result. Round 2 buys no seed replicates,
    # so without this the threshold silently falls back to a hardcoded 5% and a verdict
    # computed against a constant reads exactly like one computed against a measurement.
    bands, band_src = {}, {}
    for arm in spec.NOISE_ARMS:
        name = f"noise_{arm}.json"
        cands = (_RUNMAP or {}).get(name) or (
            [os.path.join(spec.OUTPUT, name)]
            if os.path.exists(os.path.join(spec.OUTPUT, name)) else [])
        if not cands:
            continue
        runs = [r for c in cands for r in json.load(open(c))["runs"]]
        per_lane = {}
        for lane in runs[0]["bpb"]:
            per_lane[lane] = spread_pct([r["bpb"][lane] for r in runs])
        bands[arm] = per_lane
        # A band carried in from an earlier run is legitimate but must be labelled: it
        # was measured at a different token budget, and quoting it as this run's noise
        # is the borrowed-denominator mistake in a new costume.
        band_src[arm] = dict(files=cands, n_runs=len(runs),
                             tokens=sorted({r.get("tokens") for r in runs}),
                             borrowed=any("gpu" in c or "shard" in c for c in cands))

    # ---------------------------------------------------------- diagnostics
    diags, scales = {}, {}
    # Round 1 named its stages small/large; round 2 names them r1/r2. Discover which are
    # actually present rather than hardcoding, so one analyzer serves both and a renamed
    # stage cannot silently produce an analysis with no verdict in it.
    present = sorted({os.path.basename(k).split("_")[0]
                      for k in ((_CKMAP or {}) if _CKMAP else
                                {os.path.basename(p): p
                                 for p in glob.glob(os.path.join(CK, "*.pt"))})})
    for scale in [s for s in ("small", "large", "r1", "r2") if s in present]:
        # Checkpoints are named {job}_{arm}_{seed}.pt and the job for arm A at a given
        # scale is itself "{scale}_A" -- so the oracle file is small_A_A_1234.pt, with A
        # appearing twice. Getting this wrong finds no oracle, skips every diagnostic and
        # writes an analysis.json with no C1 verdict at all, silently.
        okey = f"{scale}_A_A_1234.pt"
        oracle_p = (_CKMAP or {}).get(okey) or os.path.join(CK, okey)
        if not os.path.exists(oracle_p):
            print(f"  [{scale}] no oracle checkpoint ({okey}) -- diagnostics skipped")
            continue
        oracle, _ = load(oracle_p, tables, dev)
        out = {}
        pool = (sorted(v for k, v in _CKMAP.items() if k.startswith(f"{scale}_")
                       and k.endswith("_1234.pt")) if _CKMAP
                else sorted(glob.glob(os.path.join(CK, f"{scale}_*_1234.pt"))))
        for ck in pool:
            arm_key = os.path.basename(ck).split("_")[1]
            model, _ = load(ck, tables, dev)
            d = evaluate.decode_diagnostics(model, oracle, data, bb, lb,
                                            lanes=data.lanes, max_blocks=48,
                                            batch=4, topk=5)
            out[arm_key] = {lane: evaluate.aggregate(b) for lane, b in d.items()}
            del model
        scales[scale] = out
        diags[scale] = out
        del oracle

    # ---------------------------------------------------------- C1 verdict
    verdict = {}
    for scale, out in scales.items():
        if not {"D", "E"} <= set(out):
            continue
        lanes_supporting, detail = [], {}
        for lane in out["D"]:
            amb_gap = (out["D"][lane]["ambiguous"].get("chimera_bp", 0)
                       - out["E"][lane]["ambiguous"].get("chimera_bp", 0))
            con_gap = (out["D"][lane]["confident"].get("chimera_bp", 0)
                       - out["E"][lane]["confident"].get("chimera_bp", 0))
            band = bands.get("E", {}).get(lane) or bands.get("D", {}).get(lane)
            src = ("measured" if band is not None and not any(
                       v.get("borrowed") for v in band_src.values())
                   else "borrowed" if band is not None else "DEFAULT")
            # Noise band is a percentage on bpb; convert to a bp threshold on a rate.
            thresh_bp = round((band if band is not None else 5.0) * 100)
            # A lane whose threshold is a hardcoded constant cannot support a claim. It
            # is reported with its gaps so the reader can see them, and excluded from
            # the verdict rather than counted as if a band had been measured.
            ok = (src != "DEFAULT" and amb_gap > thresh_bp and con_gap <= thresh_bp)
            detail[lane] = dict(ambiguous_gap_bp=amb_gap, confident_gap_bp=con_gap,
                                threshold_bp=thresh_bp, threshold_source=src,
                                supports=bool(ok),
                                n_ambiguous=out["D"][lane]["ambiguous"].get("n", 0))
            if ok:
                lanes_supporting.append(lane)
        srcs = {d["threshold_source"] for d in detail.values()}
        verdict[scale] = dict(
            lanes_supporting=sorted(lanes_supporting),
            n_lanes_supporting=len(lanes_supporting),
            c1_supported=len(lanes_supporting) >= 2 and "DEFAULT" not in srcs,
            threshold_sources=sorted(srcs),
            threshold_provenance=band_src,
            inconclusive_reason=("no noise band available; thresholds are a hardcoded "
                                 "default and no lane can support a claim"
                                 if "DEFAULT" in srcs else None),
            per_lane=detail)

    # ---------------------------------------------------------- C5: is removal free?
    # The headline claim of round 2, and distinct from C1. C1 asks WHY the naive byte
    # head fails (conditional independence). C5 asks the thing the instructor would have
    # to believe to delete his output head: does the byte-shaped head COST anything at a
    # size where the model is actually trained?
    #
    # Two conditions per lane, both against arm A's own seed noise band:
    #   bits/byte  -- E within A's band. The only currency in which a V-softmax and a
    #                 32x257 grid are comparable at all.
    #   exact rate -- E's free-running exact-decode rate within A's band. bits/byte is
    #                 teacher-forced and structurally blind to joint-decode failure
    #                 (D29), so parity on bpb alone is not parity.
    c5 = {}
    for scale, out in scales.items():
        rec_a, rec_e = load_run(f"{scale}_A.json"), load_run(f"{scale}_E.json")
        if not (rec_a and rec_e) or not {"A", "E"} <= set(out):
            continue
        per_lane, free_lanes = {}, []
        for lane in sorted(rec_a.get("bpb", {})):
            band = (bands.get("A", {}).get(lane) or bands.get("E", {}).get(lane))
            src = "measured" if band is not None and not any(
                v.get("borrowed") for v in band_src.values()) else (
                "borrowed" if band is not None else "DEFAULT")
            a_bpb, e_bpb = rec_a["bpb"].get(lane), rec_e["bpb"].get(lane)
            if a_bpb is None or e_bpb is None:
                continue
            bpb_delta_pct = 100 * (e_bpb - a_bpb) / a_bpb
            a_ex = out["A"].get(lane, {}).get("all", {}).get("exact_bp")
            e_ex = out["E"].get(lane, {}).get("all", {}).get("exact_bp")
            ex_delta_bp = (None if a_ex is None or e_ex is None else a_ex - e_ex)
            thr = band if band is not None else 5.0
            bpb_ok = bpb_delta_pct <= thr
            # exact-rate parity is judged on the same percentage band, applied to A's rate
            ex_ok = (None if ex_delta_bp is None or not a_ex
                     else (100 * ex_delta_bp / a_ex) <= thr)
            ok = (src != "DEFAULT" and bpb_ok and ex_ok is not False)
            per_lane[lane] = dict(a_bpb=a_bpb, e_bpb=e_bpb,
                                  bpb_delta_pct=round(bpb_delta_pct, 3),
                                  a_exact_bp=a_ex, e_exact_bp=e_ex,
                                  exact_delta_bp=ex_delta_bp,
                                  band_pct=band, threshold_source=src,
                                  bpb_within_noise=bool(bpb_ok),
                                  exact_within_noise=ex_ok, free=bool(ok))
            if ok:
                free_lanes.append(lane)
        n = len(per_lane)
        srcs = {d["threshold_source"] for d in per_lane.values()}
        c5[scale] = dict(
            lanes_free=sorted(free_lanes), n_lanes_free=len(free_lanes), n_lanes=n,
            # pre-registered: refuted if the gap exceeds noise in >=3 of 8 lanes
            c5_supported=(n > 0 and (n - len(free_lanes)) < 3 and "DEFAULT" not in srcs),
            threshold_sources=sorted(srcs),
            inconclusive_reason=("no noise band; every threshold is a hardcoded default"
                                 if "DEFAULT" in srcs else None),
            per_lane=per_lane)

    # ---------------------------------------------------------- parameter table (C4)
    from kron.heads import head_param_count
    scale_table = []
    for V in spec.SCALE_TABLE_VOCABS:
        d = spec.V5_D_MODEL
        dense_in = V * d
        dense_out = V * d
        grid = head_param_count("grid", d, V)
        proj = spec.CHAR_DIM * spec.POS_DIM * d
        scale_table.append(dict(
            vocab=V, d_model=d,
            dense_untied_pair=dense_in + dense_out,
            dense_adamw_gb=round((dense_in + dense_out) * spec.BYTES_PER_PARAM_ADAMW / 2**30, 2),
            kron_in=proj, kron_out_untied=grid,
            kron_tied_total=proj + d * spec.POS_DIM,
            kron_tied_adamw_gb=round((proj + d * spec.POS_DIM)
                                     * spec.BYTES_PER_PARAM_ADAMW / 2**30, 2),
            reduction_x=round((dense_in + dense_out) / (proj + d * spec.POS_DIM), 2)))

    report = dict(noise_bands=bands, diagnostics=diags, c1=verdict, c5=c5,
                  scale_table=scale_table)
    with open(os.path.join(spec.OUTPUT, "analysis.json"), "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    for scale, v in verdict.items():
        print(f"[{scale}] C1 {'SUPPORTED' if v['c1_supported'] else 'NOT SUPPORTED'} "
              f"-- {v['n_lanes_supporting']} lanes: {v['lanes_supporting']}")
    for row in scale_table:
        print(f"V={row['vocab']:>9,}  dense pair {row['dense_untied_pair']/1e6:>8.1f}M "
              f"({row['dense_adamw_gb']:>6.2f} GB)  ->  tied byte basis "
              f"{row['kron_tied_total']/1e6:>6.1f}M "
              f"({row['kron_tied_adamw_gb']:.2f} GB)  {row['reduction_x']}x")
    print("wrote analysis.json")


if __name__ == "__main__":
    main()
