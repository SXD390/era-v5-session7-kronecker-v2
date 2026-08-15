# Kronecker Embedding V2 — Problem 5: deleting the vocabulary-sized output head

**ERA V5, Session 7 — Embeddings & Model Internals**

Solving **Problem 5** of the five posed in the session: *"Kronecker is forward deterministic. How do I make a reverse of this? If we can do this, then we can get rid of the final head as well! Then we can have a vocab of 1M as well without any issues!"*

## The claim

The codec is **already invertible**, and always was. What is ill-posed is *regressing* a continuous code vector, because a regression target has no reason to land on the discrete manifold of valid codes.

> **Don't regress the code. Classify the grid.**

In the raw code, byte column `p < L` holds exactly one nonzero entry among `char_dim = 256` rows, because a byte position has exactly one byte value. Z-normalisation is `(x - mean)/std` with a positive scalar `std` — a strictly increasing affine map, which cannot reorder a column. So argmax over the byte-value axis recovers every byte, and the first all-flat column recovers `L`.

Measured on the real 32,768-token vocabulary at `pos_dim = 32`:

- **C0a — byte recovery: 32,768/32,768 exact.** Not approximate. Exact, at every `pos_dim` from 4 to 96.

- **C0b — token-id recovery: 32,732/32,768 (9989bp).** Capped by 43 tokens that share their first 32 bytes with another token.


Those two are not in tension. The bytes come back perfectly; you just cannot always say *which vocabulary entry* they came from — and a model that predicts bytes never needs to.

## The collision ceiling, and why it is nearly vacuous here

Two tokens sharing their first `pos_dim` bytes produce an identical code, so no decoder can ever separate them. That is the hard ceiling on any inverse.

| pos_dim | colliding tokens | rate | of which degenerate | truncated |
|---:|---:|---:|---:|---:|
| 4 | 20948 | 6393bp | 63bp | 21048 |
| 8 | 4298 | 1312bp | 207bp | 6425 |
| 12 | 461 | 141bp | 1410bp | 902 |
| 16 | 80 | 24bp | 7250bp | 155 |
| 24 | 54 | 16bp | 8148bp | 63 |
| 32 | 43 | 13bp | 8140bp | 42 |
| 48 | 23 | 7bp | 6522bp | 22 |
| 64 | 6 | 2bp | 5000bp | 9 |
| 96 | 0 | 0bp | 0bp | 0 |

**Read this honestly.** At the shipped `pos_dim = 32`, 8140bp of the colliding tokens are *degenerate* — runs of a single repeated byte (spaces, dashes, box-drawing). The semantically interesting collisions essentially do not exist in this vocabulary. So the collision ceiling is **not** the thing that makes this problem hard, and a near-zero collision rate must not be read as "the reverse problem is solved." It only ever tested the codec's arithmetic, never the learning question.

## The measurement that does not work, and why

Bits per byte is the **only** currency in which a 32,768-way softmax and a 32×256 byte grid can be compared — they do not share an output space, so nats-per-token is not even defined between them.

But bits/byte is computed under **teacher forcing**: every byte position is scored against the ground-truth previous byte. A head that correctly assigns p=0.5 to "cat" and p=0.5 to "dog" scores *identically* whether it factorises independently or autoregressively, because teacher forcing hands it the correct previous byte either way.

> **Teacher-forced loss is structurally blind to mode mixing.** Reporting "same bits/byte, so the head swap is free" would be measuring the wrong thing.

So the crux metrics are computed under **free-running self-decode**, where the model must commit to its own bytes.

## Proof the metric can see the phenomenon

Before any result that uses the chimera metric, the metric is shown able to detect mode mixing where mode mixing is present **by construction**.

Take one context whose true continuation distribution is `cat 0.40 / dot 0.35 / cog 0.25` and read off the per-position marginals:

```
pos 0   c = 0.40+0.25 = 0.65   d = 0.35             -> argmax 'c'
pos 1   a = 0.40                o = 0.35+0.25 = 0.60  -> argmax 'o'
pos 2   t = 0.40+0.35 = 0.75   g = 0.25             -> argmax 't'
```

A head that models each position independently and gets **every marginal exactly right** emits `cot` — which is none of the three candidates. This is not approximation error. It is what conditional independence *is*.

| context | H(dist) nats | independent head | autoregressive head |
|---|---:|---|---|
| deterministic | -0.000 | `cat` (exact) | `cat` (exact) |
| near_certain | 0.199 | `cat` (exact) | `cat` (exact) |
| mild | 0.802 | `cat` (exact) | `cat` (exact) |
| ambiguous | 1.081 | `cot` (chimera) | `cat` (exact) |
| balanced | 1.099 | `cot` (chimera) | `cat` (exact) |

**Gate: PASS.** Chimeras in ambiguous contexts: independent 2/2, autoregressive 0/2. In near-deterministic contexts: 0/2. Both halves matter — a metric that fires everywhere is useless.

No transformer is involved: the heads train directly off a fixed context vector, so nothing but the head factorisation can explain the result.

## The arms

A 2×2 factorial over {input codec} × {output head}, then the fix, then the controls that de-confound it.

| arm | input | output | isolates |
|---|---|---|---|
| **A** | bpe | vsoftmax | control -- Session 5's model, unmodified |
| **B** | kronecker | vsoftmax | the input codec alone |
| **C** | bpe | grid | the output head alone |
| **D** | kronecker | grid | the naive V2 -- independent per-position classification |
| **Dp** | kronecker | grid (capacity-matched) | de-confounds 'E won because it has more parameters' |
| **E** | kronecker | grid_ar | the proposed fix -- byte p conditioned on bytes < p |
| **F** | kronecker | grid_latent | the instructor's own suggested direction, tested honestly |
| **Dt** | kronecker | grid (tied) | one matrix serving both directions |
| **E96** | kronecker | grid_ar | is E's decoder capacity-limited? |
| **E128** | kronecker | grid_ar | is E's decoder capacity-limited? |
| **E192** | kronecker | grid_ar | is E's decoder capacity-limited? |
| **E256** | kronecker | grid_ar | is E's decoder capacity-limited? |

A/B/C/D is a genuine factorial so a bits/byte delta is attributable to the input *or* the output, not to both at once. **E must beat D′, not just D** — otherwise the win is parameter count, not factorisation.

## What it buys (C4 — arithmetic, not statistics)

The byte head is `d_model × (pos_dim · char_dim)`. There is no `V` in it. And the input projection `Linear(D, d_model)` and the byte head `Linear(d_model, D)` are **exact transposes**, so one matrix can serve both directions — the *tied byte basis*.

At V5's reference shape (`d_model = 8,096`, AdamW mixed precision at 16 bytes/param):

| vocab | dense untied pair | AdamW state | tied byte basis | AdamW state | cut |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 0.531B | 7.91 GB | 66.6M | 0.99 GB | **8.0×** |
| 131,072 | 2.122B | 31.62 GB | 66.6M | 0.99 GB | **31.9×** |
| 1,000,000 | 16.192B | 241.28 GB | 66.6M | 0.99 GB | **243.2×** |

This also answers the session's own argument against weight tying. That argument — input wants *meaning*, output wants *discrimination* — is about **vocabulary rows**. In the byte basis both directions are the same job: mapping between byte-grid space and model space.

## The fourth axis: the vocabulary head costs bandwidth too

The saving above is counted in parameters and optimizer state. There is a third and a fourth cost that only show up once the thing is running, and they are paid **every step** rather than once:

The output head materialises a logits tensor. A vocabulary softmax produces `[N, 32,768]`; the byte grid produces `[N, 32, 257]` — `32·257 = 8,224` classes per position against `32,768`, a **3.98× smaller tensor**, allocated and written and read back on every forward and backward.

At the local shape (batch 32 × seq 512) that is **2.00 GB** of logits per step versus **0.50 GB** — against just **0.30 GB** of parameters, gradients and AdamW moments for the entire vocabulary-softmax model. The activation for one step is an order of magnitude larger than every weight in the network.


### And the utilisation number does not mean what it looks like

Measured on the running boxes:

| shard | job | gpu util | MFU | logits-traffic floor |
|---|---|---:|---:|---:|
| 2 | small_C | 96% | 13.24% | 13.2% of peak |
| 2 | small_F | 96% | 5.97% | 8.3% of peak |
| 0 | noise_A | 97% | 11.20% | 7.6% of peak |
| 1 | small_B | 98% | 6.87% | 6.9% of peak |
| 3 | small_D | 96% | 6.03% | 11.1% of peak |

`nvidia-smi`'s `utilization.gpu` sits at 96–98%, which reads like a saturated device. It is not: it reports the **fraction of sample time with at least one kernel resident**, not the fraction of math units in use.


MFU is **23.7–52.5%** — quoted against the **fp32** peak of 31.5 TFLOP/s, because that is the precision these runs actually use. `train_kron` has no `autocast` and PyTorch leaves `matmul.allow_tf32` off by default, so no tensor core is engaged at all. Against the bf16 tensor-core peak the same throughput reads **6.0–13.2%**, which is the number to quote only if the point being made is *how much is left on the table by not using tensor cores* — roughly 4×. Logits traffic accounts for **6.9–13.2%** of peak bandwidth.


So the device is compute-bound and about half saturated in the precision it is running, not starved on kernel size: every GEMM in the trunk produces 256–32,768 output tiles against 80 SMs, and every arithmetic intensity sits above the fp32 machine balance of 52 FLOP/byte. The headroom is precision, not batch size — `B*T = 16,384` rows already fills the machine.

> **Two honest caveats.** The bandwidth number is a *floor*: it counts only logits traffic and ignores weights, activations and optimizer state, so real traffic is higher. And `utilization.memory` is a duty cycle, not a fraction of peak bandwidth — conflating the two is precisely the denominator error this course has now made five times. Settling whether this workload is bandwidth-limited requires a profiler measuring achieved GB/s, which was not run.


The practical consequence is that a bigger batch is **not** the free win it looks like here — `B*T` already fills the SM array, so widening it buys ~5%, and logits traffic scales linearly with it. Nor is the lever kernel size: every trunk GEMM already produces hundreds to tens of thousands of output tiles against 80 SMs. **The lever is precision.** TF32 is one line (`torch.backends.cuda.matmul.allow_tf32 = True`) and doubles the peak; bf16 autocast quadruples it. Neither is used here, deliberately — changing the arithmetic mid-experiment would add a second difference between arms. But the finding that matters for this assignment is the 3.98× one: the vocabulary-sized head is not only a parameter and optimizer-state cost, it is an activation-memory and bandwidth cost at every step, and deleting it collects on all four axes.

## Measured results

### Noise floor first

Three seeds per arm, `spread_pct = 100·(max−min)/mean` — Session 5's `e0_noise` method unchanged, including its caveat that three seeds is a sanity band and not a confidence interval.

| arm | agentic | code | indic | longctx | math | reason | stem | web |
|---|---|---|---|---|---|---|---|---|
| D | 9.14% | 5.32% | 2.47% | 1.43% | 10.14% | 2.68% | 4.48% | 1.55% |
| E | 6.03% | 5.02% | 3.48% | 1.30% | 28.50% | 2.76% | 3.57% | 0.89% |

### C1 at the r1 scale — SUPPORTED

Lanes supporting: 5 (agentic, code, indic, reason, stem). C1 requires the D−E chimera gap to exceed noise in the ambiguous band, **not** exceed it in the confident band, and replicate in ≥2 lanes.

| lane | ambiguous gap | confident gap | threshold | supports |
|---|---:|---:|---:|:--:|
| agentic | 1402bp | 55bp | 603bp | yes |
| code | 1736bp | 126bp | 502bp | yes |
| indic | 2995bp | 26bp | 348bp | yes |
| longctx | 3536bp | 988bp | 130bp | no |
| math | 1010bp | 47bp | 2850bp | no |
| reason | 4059bp | 86bp | 276bp | yes |
| stem | 2459bp | 63bp | 357bp | yes |
| web | 3272bp | 1373bp | 89bp | no |

Budget for this scale: **504M tokens** against arm A's **20.0M total parameters** = **25.24 tokens/parameter**, against a Chinchilla-optimal ~20 — i.e. **at or above** the compute-optimal budget.

(The rung is named for its **11.6M trunk** — the non-vocabulary budget, which is the only one identical across arms. The ratio above uses arm A's *total*, because that is the denominator Chinchilla's ~20 is stated on and the one round 1 quoted. On the trunk the same run is 43.48 tokens/parameter; the two figures are not interchangeable.)


### C1 at the r2 scale — SUPPORTED

Lanes supporting: 5 (agentic, code, indic, reason, stem). C1 requires the D−E chimera gap to exceed noise in the ambiguous band, **not** exceed it in the confident band, and replicate in ≥2 lanes.

| lane | ambiguous gap | confident gap | threshold | supports |
|---|---:|---:|---:|:--:|
| agentic | 1498bp | 14bp | 603bp | yes |
| code | 1868bp | 100bp | 502bp | yes |
| indic | 2728bp | 10bp | 348bp | yes |
| longctx | 3418bp | 669bp | 130bp | no |
| math | 1095bp | 27bp | 2850bp | no |
| reason | 3719bp | 37bp | 276bp | yes |
| stem | 2323bp | 16bp | 357bp | yes |
| web | 3152bp | 865bp | 89bp | no |

Budget for this scale: **504M tokens** against arm A's **43.7M total parameters** = **11.55 tokens/parameter**, against a Chinchilla-optimal ~20 — i.e. **2× undertrained**.

(The rung is named for its **30.0M trunk** — the non-vocabulary budget, which is the only one identical across arms. The ratio above uses arm A's *total*, because that is the denominator Chinchilla's ~20 is stated on and the one round 1 quoted. On the trunk the same run is 16.79 tokens/parameter; the two figures are not interchangeable.)


## ⭐ The residual penalty is decoder capacity, not the data

The section above concludes that deleting the head costs bits/byte and that the cost is a property of the lane. **That conclusion is wrong**, and the experiment that overturned it is below. It is left in place rather than deleted, because the sequence is the finding.

Arm E replaces an 8,388,608-parameter vocabulary matrix with an autoregressive byte decoder of about **100,000 parameters**. Adding that AR structure closed two-thirds of the gap the naive grid leaves. Nobody asked whether 100K was *enough* of it.

| decoder width | head params | mean bits/byte | penalty vs the V-softmax |
|---:|---:|---:|---:|
| 64 | 100,864 | 1.5775 | **+34.0%** |
| 96 | 175,872 | 1.4846 | **+26.1%** |
| 128 | 267,264 | 1.4168 | **+20.3%** |

All arms trained on 349,995,008 tokens, identical in every respect but decoder width. The baseline width was *rerun* at this token count rather than borrowed from the main run, so the sweep varies one thing. **Every lane improves at every step**, and the curve is still falling at the widest measured point.

And **corr(per-lane penalty, gain from widening) = +0.936** across all eight lanes with no exclusions — against bytes/token (−0.197), training epochs (+0.078), lane difficulty (−0.070) and tokenizer efficiency (+0.223), all of which failed. **The lanes where the byte head does worst are exactly the lanes where it is most capacity-starved.** The per-lane ordering looked immovable under scaling because every scaling experiment added capacity to the *trunk* while the bottleneck sat in the *head*.

| lever | params added | penalty points bought | params per point |
|---|---:|---:|---:|
| 2.6× the whole trunk | 18,436,768 | 5.5 | 3,352,140 |
| decoder width 64 → 128 | 166,400 | 13.7 | 12,146 |

Two orders of magnitude more parameter-efficient, and the head stays vocabulary-independent, so the reduction at large V is untouched. **The saturation point is unmeasured** — that is the next experiment, and it is the honest limit of this result.


## The run, as it happened

The localhost dashboard reads a stdlib-only agent on the box over SSM-authorised port 8777, scraping only things the run already writes — `nvidia-smi`, the per-job training logs, the output directory — so it adds no instrumentation to the training path and cannot change a result.


![Four arms of R1 training in parallel, one per A10G](docs/img/dashboard-r1-four-arms.png)

**R1, all four arms in parallel.** 555.6k tok/s aggregate across the box, four A10Gs at 98–100%, hottest 72 °C. The per-arm throughput spread is the thesis showing up in wall-clock: `r1_D` runs at 169.4k tok/s against `r1_A`'s 116.5k on an *identical trunk*, because D emits a 32×257 byte grid where A materialises a 32,768-way logits tensor.


![Both rungs running concurrently with per-GPU arm attribution](docs/img/dashboard-both-rungs.png)

**Both rungs at once, after rescheduling.** Two cards fell idle when `r1_D` and `r1_Dt` finished early. Makespan is set by the *longest* job, so filling them with the two short R2 arms would have gained nothing — the two **long** arms went on instead, moving the finish 20:09 → 19:57. The arms are independent models; nothing required `r2_E` to wait for `r1_E`.

Read the reserved-memory column: **`r2_A` holds 13.3 GB against `r2_E`'s 9.6 GB** on the same trunk. That 3.7 GB is the vocabulary logits tensor and its gradient — the cost the byte head deletes, visible live rather than only in the parameter table. (`reserved` is `nvidia-smi`'s figure, which is PyTorch's reserved pool, not live tensors — identical arms differ by GB on allocator history alone.)


![Round 1's job table showing the same arm trained on four shards](docs/img/round1-oracle-duplication.png)

**Round 1, for contrast — and the reason round 2 used one box.** Four independent instances each had to train their own copy of the oracle arm, so `small_A` and `noise_A` appear four times over, once per shard. Sharding was right; duplicating the shared dependency was not (D32). One box fixes it: arm A is trained once and the other arms read it off local disk.

Also visible: `small_F`, the latent/KL arm — the instructor's own suggested direction — sitting at **loss 5822.9087 with gradient norm 217.202** while every other arm is between 4 and 9. It produced 100% hallucination at both scales and is reported as unresolved rather than refuted, because it is confounded with the same undertraining as everything else in that run.


## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch numpy tokenizers pytest

python src/kron/preflight.py          # C0 gates + collision sweep (CPU, seconds)
python src/kron/positive_control.py   # the metric can see mode mixing (CPU)
python -m pytest tests/ -q            # invariants

python tools/gpu.py preflight         # read-only AWS check, free
python tools/gpu.py bundle            # code tarball
python tools/gpu.py prepare           # S3 + IAM + upload, cents
python tools/gpu.py launch --yes      # SPENDS MONEY
python tools/gpu.py collect           # pull artifacts back
```

## File map

| path | what |
|---|---|
| `src/kron/codec.py` | the codec and its exact inverse |
| `src/kron/embedding.py` | byte tables, collision report, Kronecker input path |
| `src/kron/heads.py` | H0 V-softmax, H1 byte grid, H2 AR byte decoder, H3 latent |
| `src/kron/model.py` | Session 5's trunk with both ends swappable |
| `src/kron/evaluate.py` | bits/byte, and the free-running decode diagnostics |
| `src/kron/preflight.py` | C0 gates, collision sweep |
| `src/kron/positive_control.py` | proof the chimera metric works |
| `tools/gpu.py` | the EC2 pipeline, rehearsable up to the point money starts |
| `tools/run_protocol.py` | job sharding across independent boxes |
| `tools/analyze.py` | adjudicates C1 from artifacts |
| `tools/build_readme.py` | this file's generator |
