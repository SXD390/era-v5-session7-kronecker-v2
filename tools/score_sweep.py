"""Does the byte decoder's capacity explain the remaining bits/byte penalty?

Round 2 left one lever untested. Arm E replaces an 8.4M-parameter vocabulary matrix (at
d_model=256) with a ~100K-parameter autoregressive byte decoder, and adding that AR
structure closed 76 of the 104-point gap the independent grid leaves. Nobody asked whether
100K is ENOUGH of it.

Four widths, identical in every other respect, same 350M tokens, same rung. The baseline
width is rerun rather than borrowed from r1_E, which trained on 504.5M -- matching the
token count is what makes this one variable instead of two.

Reports each width against the width-64 baseline, and against arm A where available.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from kron import spec  # noqa: E402
import analyze  # noqa: E402

WIDTHS = (64, 96, 128, 192)


def main():
    bundle = sys.argv[1] if len(sys.argv) > 1 else os.path.join(spec.OUTPUT, "gpu_r2")
    analyze._RUNMAP = analyze.gather(bundle)[1]
    runs = {w: analyze.load_run(f"sw_E{w}.json") for w in WIDTHS}
    have = [w for w in WIDTHS if runs[w]]
    if not have:
        print("no sweep records yet")
        return 0
    base = runs[have[0]]
    lanes = sorted(base["bpb"])
    print(f"decoder-width sweep — {len(have)} of {len(WIDTHS)} arms, "
          f"{base['tokens']:,} tokens each\n")
    print(f"{'lane':9}" + "".join(f"{'w='+str(w):>10}" for w in have)
          + f"{'w64->wmax':>12}")
    tot = {w: 0.0 for w in have}
    for l in lanes:
        vals = [runs[w]["bpb"][l] for w in have]
        gain = 100 * (vals[0] - vals[-1]) / vals[0]
        for w, v in zip(have, vals):
            tot[w] += v
        print(f"{l:9}" + "".join(f"{v:10.4f}" for v in vals) + f"{gain:11.1f}%")
    print(f"\n{'mean':9}" + "".join(f"{tot[w]/len(lanes):10.4f}" for w in have))
    b, m = tot[have[0]] / len(lanes), tot[have[-1]] / len(lanes)
    print(f"\n  width {have[0]} -> {have[-1]}: mean bits/byte {b:.4f} -> {m:.4f} "
          f"({100*(b-m)/b:+.1f}%)")
    # what this does to the head-removal penalty, using arm A at the same rung
    a = analyze.load_run("r1_A.json")
    if a:
        pa = sum(a["bpb"][l] for l in lanes) / len(lanes)
        print(f"\n  arm A (r1, 504.5M tok) mean bpb {pa:.4f}")
        for w in have:
            print(f"    width {w:3}: penalty vs A = {100*(tot[w]/len(lanes)-pa)/pa:+6.1f}%")
        print("    (arm A trained on 504.5M and the sweep on 350M, so these are indicative,"
              "\n     not matched — the matched comparison is width-to-width above)")
    out = {str(w): dict(mean_bpb=tot[w] / len(lanes), bpb=runs[w]["bpb"],
                        tokens=runs[w]["tokens"], tok_per_s=runs[w]["tok_per_s"],
                        params_total=runs[w]["params_total"]) for w in have}
    p = os.path.join(spec.OUTPUT, "sweep_score.json")
    json.dump(out, open(p, "w"), indent=2, sort_keys=True)
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
