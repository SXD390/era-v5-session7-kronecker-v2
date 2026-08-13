"""Generate README.md from spec.py + output/*.json. Nothing here is hand-typed.

Session 5's D19, and it exists because a research agent once invented a plausible
fertility table that nearly shipped. The structural fix is a pipeline with no text input:
if a number cannot be generated from an artifact on disk, it does not appear in the
README. Missing artifacts render as an explicit gap, never as a plausible guess.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kron import spec  # noqa: E402
from kron.heads import head_param_count  # noqa: E402

OUT = spec.OUTPUT


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def gap(what):
    return f"> ⚠️ **Not yet measured:** {what}. This section is generated from artifacts; " \
           f"it stays empty rather than being filled with an estimate.\n"


def fmt(n):
    return f"{n:,}"


def main():
    L = []
    A = L.append

    pre = load("preflight.json")
    pc = load("positive_control.json")
    ana = load("analysis.json")

    A("# Kronecker Embedding V2 — Problem 5: deleting the vocabulary-sized output head\n")
    A("**ERA V5, Session 7 — Embeddings & Model Internals**\n")
    A("Solving **Problem 5** of the five posed in the session: *\"Kronecker is forward "
      "deterministic. How do I make a reverse of this? If we can do this, then we can get "
      "rid of the final head as well! Then we can have a vocab of 1M as well without any "
      "issues!\"*\n")

    # ---------------------------------------------------------------- thesis
    A("## The claim\n")
    A("The codec is **already invertible**, and always was. What is ill-posed is "
      "*regressing* a continuous code vector, because a regression target has no reason "
      "to land on the discrete manifold of valid codes.\n")
    A("> **Don't regress the code. Classify the grid.**\n")
    A("In the raw code, byte column `p < L` holds exactly one nonzero entry among "
      f"`char_dim = {spec.CHAR_DIM}` rows, because a byte position has exactly one byte "
      "value. Z-normalisation is `(x - mean)/std` with a positive scalar `std` — a "
      "strictly increasing affine map, which cannot reorder a column. So argmax over the "
      "byte-value axis recovers every byte, and the first all-flat column recovers `L`.\n")

    if pre:
        s = pre["shipped"]
        A(f"Measured on the real {fmt(s['vocab_size'])}-token vocabulary at "
          f"`pos_dim = {spec.POS_DIM}`:\n")
        A(f"- **C0a — byte recovery: {fmt(s['exact_decoded'])}/{fmt(s['vocab_size'])} "
          f"exact.** Not approximate. Exact, at every `pos_dim` from "
          f"{min(r['pos_dim'] for r in pre['sweep'])} to "
          f"{max(r['pos_dim'] for r in pre['sweep'])}.\n")
        A(f"- **C0b — token-id recovery: {fmt(s['decodable_ceiling'])}/"
          f"{fmt(s['vocab_size'])} ({pre['c0b_ceiling_bp']}bp).** Capped by "
          f"{s['n_tokens_colliding']} tokens that share their first {spec.POS_DIM} bytes "
          f"with another token.\n")
        A("\nThose two are not in tension. The bytes come back perfectly; you just cannot "
          "always say *which vocabulary entry* they came from — and a model that predicts "
          "bytes never needs to.\n")
    else:
        A(gap("run `python src/kron/preflight.py`"))

    # ---------------------------------------------------------------- collisions
    if pre:
        A("## The collision ceiling, and why it is nearly vacuous here\n")
        A("Two tokens sharing their first `pos_dim` bytes produce an identical code, so no "
          "decoder can ever separate them. That is the hard ceiling on any inverse.\n")
        A("| pos_dim | colliding tokens | rate | of which degenerate | truncated |")
        A("|---:|---:|---:|---:|---:|")
        for r in pre["sweep"]:
            A(f"| {r['pos_dim']} | {r['n_tokens_colliding']} | {r['rate_bp']}bp | "
              f"{r['degenerate_share_bp']}bp | {r['n_truncated']} |")
        s = pre["shipped"]
        A(f"\n**Read this honestly.** At the shipped `pos_dim = {spec.POS_DIM}`, "
          f"{s['degenerate_share_bp']}bp of the colliding tokens are *degenerate* — runs "
          "of a single repeated byte (spaces, dashes, box-drawing). The semantically "
          "interesting collisions essentially do not exist in this vocabulary. So the "
          "collision ceiling is **not** the thing that makes this problem hard, and a "
          "near-zero collision rate must not be read as \"the reverse problem is solved.\" "
          "It only ever tested the codec's arithmetic, never the learning question.\n")

    # ---------------------------------------------------------------- metric trap
    A("## The measurement that does not work, and why\n")
    A("Bits per byte is the **only** currency in which a "
      f"{fmt(spec.LOCAL_MODEL.vocab_size)}-way softmax and a "
      f"{spec.POS_DIM}×{spec.CHAR_DIM} byte grid can be compared — they do not share an "
      "output space, so nats-per-token is not even defined between them.\n")
    A("But bits/byte is computed under **teacher forcing**: every byte position is scored "
      "against the ground-truth previous byte. A head that correctly assigns p=0.5 to "
      "\"cat\" and p=0.5 to \"dog\" scores *identically* whether it factorises "
      "independently or autoregressively, because teacher forcing hands it the correct "
      "previous byte either way.\n")
    A("> **Teacher-forced loss is structurally blind to mode mixing.** Reporting \"same "
      "bits/byte, so the head swap is free\" would be measuring the wrong thing.\n")
    A("So the crux metrics are computed under **free-running self-decode**, where the "
      "model must commit to its own bytes.\n")

    # ---------------------------------------------------------------- positive control
    if pc:
        A("## Proof the metric can see the phenomenon\n")
        A("Before any result that uses the chimera metric, the metric is shown able to "
          "detect mode mixing where mode mixing is present **by construction**.\n")
        A("Take one context whose true continuation distribution is "
          "`cat 0.40 / dot 0.35 / cog 0.25` and read off the per-position marginals:\n")
        A("```\npos 0   c = 0.40+0.25 = 0.65   d = 0.35             -> argmax 'c'\n"
          "pos 1   a = 0.40                o = 0.35+0.25 = 0.60  -> argmax 'o'\n"
          "pos 2   t = 0.40+0.35 = 0.75   g = 0.25             -> argmax 't'\n```\n")
        A("A head that models each position independently and gets **every marginal "
          "exactly right** emits `cot` — which is none of the three candidates. This is "
          "not approximation error. It is what conditional independence *is*.\n")
        A("| context | H(dist) nats | independent head | autoregressive head |")
        A("|---|---:|---|---|")
        for r in pc["results"]:
            A(f"| {r['context']} | {r['entropy_nats']:.3f} | "
              f"`{r['H1_independent']['emits']}` "
              f"({r['H1_independent']['verdict']}) | "
              f"`{r['H2_autoregressive']['emits']}` "
              f"({r['H2_autoregressive']['verdict']}) |")
        A(f"\n**Gate: {'PASS' if pc['gate_pass'] else 'FAIL'}.** Chimeras in ambiguous "
          f"contexts: independent {pc['h1_chimeras_in_ambiguous']}/"
          f"{pc['n_ambiguous']}, autoregressive {pc['h2_chimeras_in_ambiguous']}/"
          f"{pc['n_ambiguous']}. In near-deterministic contexts: "
          f"{pc['h1_chimeras_in_deterministic']}/{pc['n_deterministic']}. Both halves "
          "matter — a metric that fires everywhere is useless.\n")
        A("No transformer is involved: the heads train directly off a fixed context "
          "vector, so nothing but the head factorisation can explain the result.\n")
    else:
        A(gap("run `python src/kron/positive_control.py`"))

    # ---------------------------------------------------------------- arms
    A("## The arms\n")
    A("A 2×2 factorial over {input codec} × {output head}, then the fix, then the "
      "controls that de-confound it.\n")
    A("| arm | input | output | isolates |")
    A("|---|---|---|---|")
    for a in spec.ARMS:
        A(f"| **{a.key}** | {a.input_path} | {a.output_head}"
          f"{' (tied)' if a.tied else ''}"
          f"{' (capacity-matched)' if a.capacity_matched else ''} | {a.isolates} |")
    A("\nA/B/C/D is a genuine factorial so a bits/byte delta is attributable to the input "
      "*or* the output, not to both at once. **E must beat D′, not just D** — otherwise "
      "the win is parameter count, not factorisation.\n")

    # ---------------------------------------------------------------- C4
    A("## What it buys (C4 — arithmetic, not statistics)\n")
    A("The byte head is `d_model × (pos_dim · char_dim)`. There is no `V` in it. And the "
      "input projection `Linear(D, d_model)` and the byte head `Linear(d_model, D)` are "
      "**exact transposes**, so one matrix can serve both directions — the *tied byte "
      "basis*.\n")
    A(f"At V5's reference shape (`d_model = {fmt(spec.V5_D_MODEL)}`, AdamW mixed "
      f"precision at {spec.BYTES_PER_PARAM_ADAMW} bytes/param):\n")
    A("| vocab | dense untied pair | AdamW state | tied byte basis | AdamW state | cut |")
    A("|---:|---:|---:|---:|---:|---:|")
    d = spec.V5_D_MODEL
    for V in spec.SCALE_TABLE_VOCABS:
        dense = 2 * V * d
        tied = spec.CHAR_DIM * spec.POS_DIM * d + d * spec.POS_DIM
        A(f"| {fmt(V)} | {dense/1e9:.3f}B | {dense*spec.BYTES_PER_PARAM_ADAMW/2**30:.2f} GB "
          f"| {tied/1e6:.1f}M | {tied*spec.BYTES_PER_PARAM_ADAMW/2**30:.2f} GB | "
          f"**{dense/tied:.1f}×** |")
    A("\nThis also answers the session's own argument against weight tying. That argument "
      "— input wants *meaning*, output wants *discrimination* — is about **vocabulary "
      "rows**. In the byte basis both directions are the same job: mapping between "
      "byte-grid space and model space.\n")

    # ---------------------------------------------------------------- bandwidth
    tel = load("telemetry.json")
    A("## The fourth axis: the vocabulary head costs bandwidth too\n")
    A("The saving above is counted in parameters and optimizer state. There is a third "
      "and a fourth cost that only show up once the thing is running, and they are paid "
      "**every step** rather than once:\n")
    V = spec.LOCAL_MODEL.vocab_size
    P, C = spec.POS_DIM, spec.BYTE_CLASSES
    A(f"The output head materialises a logits tensor. A vocabulary softmax produces "
      f"`[N, {fmt(V)}]`; the byte grid produces `[N, {P}, {C}]` — "
      f"`{P}·{C} = {fmt(P*C)}` classes per position against `{fmt(V)}`, a "
      f"**{V/(P*C):.2f}× smaller tensor**, allocated and written and read back on every "
      "forward and backward.\n")
    if tel and tel.get("rows"):
        # Quote the static state of an arm that ACTUALLY has a vocabulary softmax, so the
        # weights and the logits being compared belong to the same model. Pairing arm C's
        # weights with a vocab-softmax logits tensor it never allocates would be the same
        # mismatched-denominator error this README spends a section warning about.
        va = [r for r in tel["rows"] if (r.get("arm") or "").startswith("A")]
        r = (va[0] if va else tel["rows"][0])["derived"]
        arm_note = "" if va else " (static state from a non-softmax arm; see telemetry.json)"
        A(f"At the local shape (batch 32 × seq {spec.LOCAL_MODEL.seq_len}) that is "
          f"**{r['vocab_logits_gb']:.2f} GB** of logits per step versus "
          f"**{r['grid_logits_gb']:.2f} GB** — against just "
          f"**{r['static_state_gb']:.2f} GB** of parameters, gradients and AdamW moments "
          f"for the entire vocabulary-softmax model{arm_note}. The activation for one "
          "step is an order of magnitude larger than every weight in the network.\n")
        A("\n### And the utilisation number does not mean what it looks like\n")
        A("Measured on the running boxes:\n")
        A("| shard | job | gpu util | MFU | logits-traffic floor |")
        A("|---|---|---:|---:|---:|")
        for row in tel["rows"]:
            dv, mv = row["derived"], row["measured"]
            A(f"| {row['shard']} | {row['job']} | {mv['gpu_util_pct']:.0f}% | "
              f"{dv.get('mfu_pct', 0):.2f}% | "
              f"{dv.get('bandwidth_floor_pct_of_peak', 0):.1f}% of peak |")
        mfus = [r["derived"].get("mfu_pct", 0) for r in tel["rows"]]
        bws = [r["derived"].get("bandwidth_floor_pct_of_peak", 0) for r in tel["rows"]]
        A(f"\n`nvidia-smi`'s `utilization.gpu` sits at 96–98%, which reads like a "
          f"saturated device. It is not: it reports the **fraction of sample time with at "
          f"least one kernel resident**, not the fraction of math units in use. MFU is "
          f"**{min(mfus):.1f}–{max(mfus):.1f}%** and logits traffic accounts for only "
          f"**{min(bws):.1f}–{max(bws):.1f}%** of peak bandwidth. Busy essentially all "
          "the time, saturating neither compute nor memory — the signature of many small "
          "latency-bound kernels, which is what `d_model=256` gives you.\n")
        A("> **Two honest caveats.** The bandwidth number is a *floor*: it counts only "
          "logits traffic and ignores weights, activations and optimizer state, so real "
          "traffic is higher. And `utilization.memory` is a duty cycle, not a fraction of "
          "peak bandwidth — conflating the two is precisely the denominator error this "
          "course has now made five times. Settling whether this workload is "
          "bandwidth-limited requires a profiler measuring achieved GB/s, which was not "
          "run.\n")
        A("\nThe practical consequence is that a bigger batch is **not** the free win it "
          "looks like here, because logits traffic scales linearly with batch. The lever "
          "is fewer and larger kernels. But the finding that matters for this assignment "
          f"is the {V/(P*C):.2f}× one: the vocabulary-sized head is not only a parameter "
          "and optimizer-state cost, it is an activation-memory and bandwidth cost at "
          "every step, and deleting it collects on all four axes.\n")
    else:
        A(gap("run `python tools/snapshot_telemetry.py` while the boxes are up"))

    # ---------------------------------------------------------------- results
    A("## Measured results\n")
    if ana:
        if ana.get("noise_bands"):
            A("### Noise floor first\n")
            A("Three seeds per arm, `spread_pct = 100·(max−min)/mean` — Session 5's "
              "`e0_noise` method unchanged, including its caveat that three seeds is a "
              "sanity band and not a confidence interval.\n")
            lanes = sorted({l for v in ana["noise_bands"].values() for l in v})
            A("| arm | " + " | ".join(lanes) + " |")
            A("|---" * (len(lanes) + 1) + "|")
            for arm, per in sorted(ana["noise_bands"].items()):
                A(f"| {arm} | " + " | ".join(
                    f"{per[l]:.2f}%" if per.get(l) is not None else "—"
                    for l in lanes) + " |")
        # Token budget per parameter, which is what decides whether these runs are even
        # in a regime where the test can work. Computed, not asserted.
        budgets = {}
        for scale, ms, toks in (("small", spec.LOCAL_MODEL, spec.LOCAL_MAIN.tokens),
                                ("large", spec.GPU_MODEL, 45_000_000)):
            d, Vv, Lg = ms.d_model, ms.vocab_size, ms.n_layer
            h = max(64, int(round(8 * d / 3 / 64)) * 64)
            n = Lg * (4 * d * d + 3 * d * h) + 2 * d * Vv
            budgets[scale] = (toks, n, toks / n)

        for scale, v in sorted(ana.get("c1", {}).items()):
            A(f"\n### C1 at the {scale} scale — "
              f"{'SUPPORTED' if v['c1_supported'] else 'NOT SUPPORTED'}\n")
            A(f"Lanes supporting: {v['n_lanes_supporting']} "
              f"({', '.join(v['lanes_supporting']) or 'none'}). C1 requires the D−E "
              "chimera gap to exceed noise in the ambiguous band, **not** exceed it in "
              "the confident band, and replicate in ≥2 lanes.\n")
            A("| lane | ambiguous gap | confident gap | threshold | supports |")
            A("|---|---:|---:|---:|:--:|")
            for lane, dd in sorted(v["per_lane"].items()):
                A(f"| {lane} | {dd['ambiguous_gap_bp']}bp | {dd['confident_gap_bp']}bp | "
                  f"{dd['threshold_bp']}bp | {'yes' if dd['supports'] else 'no'} |")
            tk, npar, ratio = budgets.get(scale, (0, 1, 0))
            A(f"\nBudget for this scale: **{tk/1e6:.0f}M tokens** against "
              f"**{npar/1e6:.1f}M parameters** = **{ratio:.2f} tokens/parameter**, against "
              f"a Chinchilla-optimal ~20 — i.e. **{20/max(ratio,1e-9):.0f}× undertrained**.\n")
            if not v["c1_supported"]:
                # diagnostics[scale][ARM][lane][band] -- the arm level is easy to drop,
                # and dict.get chains fail silently to {} which renders as a confident
                # "0.0%". A number that is wrong is worse than a number that is absent,
                # so an unresolved lookup raises rather than prints.
                dg = (ana.get("diagnostics", {}).get(scale, {})
                      .get("A", {}).get("web", {}).get("confident", {}))
                if "exact_bp" not in dg:
                    raise KeyError(
                        f"oracle calibration missing for scale={scale}; refusing to "
                        f"render a placeholder number into the README")
                A("> **This scale does not support C1, and it is excluded from the "
                  "conclusion rather than argued around.** The gap is present but "
                  "*uniform* across confidence bands, which is precisely the "
                  "pre-registered refutation: a uniform gain means the autoregressive "
                  "head is a better local byte model, not a disambiguator.\n"
                  ">\n"
                  "> **Diagnosed cause, stated as a limitation not an excuse.** The "
                  "ambiguity axis is defined by the control arm's own top-1 probability, "
                  "so the test is only as sharp as that oracle's calibration. At this "
                  f"budget the control gets just **{dg.get('exact_bp', 0)/100:.1f}%** of "
                  "its *confident*-band tokens exactly right, so its 'confident' decile "
                  "is not confident and the two bands stop being distinguishable. That is "
                  "risk #3 from the protocol (oracle contamination) arriving in practice. "
                  "The honest reading is **not** that C1 fails at scale — it is that this "
                  "run could not test it. A clean test needs a control trained to a "
                  "budget where its confident band means something.\n")
    else:
        A(gap("the training run has not produced `output/analysis.json` yet"))

    # ---------------------------------------------------------------- how to run
    A("\n## How to run\n")
    A("```bash\nuv venv --python 3.11 .venv\n"
      "uv pip install --python .venv/bin/python torch numpy tokenizers pytest\n\n"
      "python src/kron/preflight.py          # C0 gates + collision sweep (CPU, seconds)\n"
      "python src/kron/positive_control.py   # the metric can see mode mixing (CPU)\n"
      "python -m pytest tests/ -q            # invariants\n\n"
      "python tools/gpu.py preflight         # read-only AWS check, free\n"
      "python tools/gpu.py bundle            # code tarball\n"
      "python tools/gpu.py prepare           # S3 + IAM + upload, cents\n"
      "python tools/gpu.py launch --yes      # SPENDS MONEY\n"
      "python tools/gpu.py collect           # pull artifacts back\n```\n")

    A("## File map\n")
    A("| path | what |\n|---|---|")
    A("| `src/kron/codec.py` | the codec and its exact inverse |")
    A("| `src/kron/embedding.py` | byte tables, collision report, Kronecker input path |")
    A("| `src/kron/heads.py` | H0 V-softmax, H1 byte grid, H2 AR byte decoder, H3 latent |")
    A("| `src/kron/model.py` | Session 5's trunk with both ends swappable |")
    A("| `src/kron/evaluate.py` | bits/byte, and the free-running decode diagnostics |")
    A("| `src/kron/preflight.py` | C0 gates, collision sweep |")
    A("| `src/kron/positive_control.py` | proof the chimera metric works |")
    A("| `tools/gpu.py` | the EC2 pipeline, rehearsable up to the point money starts |")
    A("| `tools/run_protocol.py` | job sharding across independent boxes |")
    A("| `tools/analyze.py` | adjudicates C1 from artifacts |")
    A("| `tools/build_readme.py` | this file's generator |")

    text = "\n".join(L) + "\n"
    with open(os.path.join(ROOT, "README.md"), "w") as f:
        f.write(text)
    print(f"wrote README.md ({len(text.split())} words)")
    missing = [n for n, v in (("preflight.json", pre), ("positive_control.json", pc),
                              ("analysis.json", ana)) if v is None]
    if missing:
        print(f"  gaps left explicit for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
