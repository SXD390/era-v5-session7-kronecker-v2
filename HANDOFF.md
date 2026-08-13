# Session 7 handoff — operational state and the next experiment

Everything below is recoverable from artifacts on disk. Nothing here is remembered.

## State

| | |
|---|---|
| Run | complete; 4 × g5.xlarge (A10G), all self-terminated cleanly |
| Spend | **$8.94** total, against $14.20 approved |
| Artifacts | 4.8 GB — `output/gpu/` locally **and** `s3://era-v5-s7-kron-862411605323` |
| S3 | retained, **not deleted**. Objects ≥128 KB → `GLACIER_IR` (millisecond reads). Small JSONs stay Standard because Glacier IR bills a 128 KB minimum per object. Lifecycle rule applies the same policy to future writes. |
| Deliverables | `README.md` + `site/index.html`, both **generated** from `output/*.json` |
| Tests | 14/14 pass (`python -m pytest tests/ -q`) |
| Published | **no.** Not pushed, not deployed to Netlify. Sudarshan's call. |
| Live infra | none. No instances, no dashboard running. Only S3 storage (~$0.02/mo). |

Nothing is billing beyond S3 storage.

## Results, in one place

- **C0a** — codec inverts exactly: 32,768/32,768 tokens, every `pos_dim` from 4 to 96.
- **C0b** — token-id ceiling 99.89% at `pos_dim=32`; 43 colliding tokens, **81.4%
  degenerate** (runs of one repeated byte). The collision ceiling is *not* what makes this
  hard.
- **C1 small (2.0 tok/param)** — SUPPORTED, 5/8 lanes. Refutation criterion correctly fired
  in `web` and `longctx` (uniform gap across confidence bands = better speller, not
  disambiguator). `math` failed on its own 28.5% noise band.
- **C1 large (0.33 tok/param)** — NOT SUPPORTED, 0/8, and **inconclusive rather than
  refuted**: the control's confident band fell to 23.6% exact (vs 56.96% small), so the
  ambiguity axis stopped separating.
- **C4** — 243.19× at V=1,000,000 (241.28 GB → 0.99 GB). Arithmetic; independent of C1.
- **Bandwidth** — 2.00 GB vs 0.50 GB of logits per step (3.98×); every weight in the model
  is 0.30 GB. MFU 6.0–13.2% at 96–98% reported "utilization".
- **F (latent/KL)** — 100% hallucination at both scales. Unresolved, not refuted.
- **E trades chimeras for hallucinations** — web/ambiguous at 124M: D 5306bp chimera /
  3880bp hallucination; E **203bp / 6313bp**. Unpredicted; worth its own investigation.

## The next experiment, in priority order

**1. The $3 one, and do this first.** Retrain the *small* arms A, D, E to ~34 tokens/param
(400M tokens each). At the measured 116k tok/s that is 57 min/arm; three boxes in parallel
is ~1 hour, ~$3. This isolates the actual confound — training adequacy, not parameter count
— and answers whether the effect survives a properly-fed model. If it dies here, the idea
has a real problem and it cost $3 to learn.

```bash
python tools/gpu.py launch --yes --on-demand --instance-type g5.xlarge --count 3
# then edit run_protocol.py --small-tokens 400000000, arms A,D,E only
```

**2. Only if (1) holds — the $13 one.** 124M at 2.0 tok/param = 270M tokens/arm, ~4.4 h each
at 17k tok/s, three in parallel. At a safer 5 tok/param it is ~$33.

**3. Two fixes that make both sharper and cheaper.**
- **Share arm A** through S3 instead of retraining it per shard. Three of four `large_A`
  runs (~44 min each) were pure waste. See D32.
- **Seeds at scale.** The large run had one seed and borrowed its noise band from the small
  runs. A claim at 124M needs its own.

## Traps already paid for — do not re-discover

- **`spec.py` walks up to `ERA_V5/`.** A flattened deployment resolves it to `/` and every
  Session 5 import dies with a bare `ModuleNotFoundError`. `ERA_V5_ROOT` overrides it and
  the path is now asserted at import. Rehearse the box layout locally before launching.
- **Byte-level BPE has a fallback token for byte `0x00`**, so encoding `<|endoftext|>` as a
  single null collides with it. Specials use a *double* null; uniqueness is asserted.
- **The stop symbol is part of `p(token)`.** Excluding it leaves the distribution
  unnormalised over variable-length strings *and* means the head never learns where tokens
  end — it emitted full 32-byte strings and every decode read as hallucination.
- **Checkpoints are `{job}_{arm}_{seed}.pt`**, so the oracle is `small_A_A_1234.pt` with `A`
  twice. Getting it wrong finds no oracle and writes an analysis with no verdict, silently.
- **`nvidia-smi` `memory.used` is PyTorch's *reserved* pool**, not live tensors. Identical
  arms showed 4.0–9.9 GB purely from allocator history.
- **Cost must be summed per-instance-lifetime.** Multiplying wall clock by *live* boxes made
  reported spend fall from $4.59 to $3.71 when a box finished.

## Rebuild from artifacts

```bash
python tools/analyze.py --from-collected output/gpu   # re-adjudicates both scales
python tools/build_readme.py && python tools/build_webapp.py
```

Both deliverables regenerate from `output/*.json` alone. If a number cannot be generated it
does not appear — and as of D31, a failed lookup raises rather than rendering a zero.
