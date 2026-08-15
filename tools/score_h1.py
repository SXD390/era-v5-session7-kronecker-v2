"""Score the pre-registered H1 against R2. No exclusions, no discretion.

PREREGISTERED_H1.md was committed before R2's numbers existed. This scores it exactly as
written: all eight lanes, correlation threshold +0.60, indic in the two lowest penalties,
web in the two highest. If the two 2-epoch lanes have to be dropped to make it work, H1
has failed -- so this refuses to drop anything.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from kron import spec  # noqa: E402
import analyze  # noqa: E402

R_THRESHOLD = 0.60


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den if den else 0.0


def penalties(bundle, rung):
    analyze._RUNMAP = analyze.gather(bundle)[1]
    a, e = analyze.load_run(f"{rung}_A.json"), analyze.load_run(f"{rung}_E.json")
    if not (a and e):
        return None
    return {l: 100 * (e["bpb"][l] - a["bpb"][l]) / a["bpb"][l] for l in sorted(a["bpb"])}


def main():
    bundle = sys.argv[1] if len(sys.argv) > 1 else os.path.join(spec.OUTPUT, "gpu_r2")
    idx = json.load(open(spec.CORPUS_INDEX))
    out = {}
    for rung in ("r1", "r2"):
        pen = penalties(bundle, rung)
        if not pen:
            print(f"{rung}: no run records yet")
            continue
        lanes = sorted(pen)
        cpt = [idx["lanes"][l]["chars_per_token"] for l in lanes]
        r = pearson(cpt, [pen[l] for l in lanes])
        ranked = sorted(lanes, key=lambda l: pen[l])
        c1 = r >= R_THRESHOLD
        c2 = "indic" in ranked[:2]
        c3 = "web" in ranked[-2:]
        print(f"\n=== {rung.upper()} — {len(lanes)} lanes, no exclusions ===")
        print(f"{'lane':9}{'chars/tok':>10}{'E penalty%':>12}")
        for l in ranked:
            print(f"{l:9}{idx['lanes'][l]['chars_per_token']:10.3f}{pen[l]:11.1f}%")
        print(f"\n  corr(chars/token, penalty) = {r:+.3f}   "
              f"(need >= +{R_THRESHOLD:.2f})  {'PASS' if c1 else 'FAIL'}")
        print(f"  indic in two lowest        : {ranked[:2]}  {'PASS' if c2 else 'FAIL'}")
        print(f"  web   in two highest       : {ranked[-2:]}  {'PASS' if c3 else 'FAIL'}")
        verdict = "SUPPORTED" if (c1 and c2 and c3) else "REFUTED"
        print(f"  H1 at {rung}: {verdict}")
        out[rung] = dict(r=round(r, 4), threshold=R_THRESHOLD, corr_pass=c1,
                         indic_lowest_two=c2, web_highest_two=c3,
                         ranked_by_penalty=ranked, penalties=pen, verdict=verdict)
    if out:
        p = os.path.join(spec.OUTPUT, "h1_score.json")
        json.dump(out, open(p, "w"), indent=2, sort_keys=True)
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
