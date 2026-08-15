# Session 7 — Kronecker Embedding V2, Problem 5
## Deleting the vocabulary-sized output head — complete experimental record

**ERA V5 · TheSchoolOfAI · 15 August 2026**

This is the full record of both rounds: every specification, every measured number, every claim tested, and every error found and corrected. Numbers are generated from artifacts in `output/`; none are typed by hand.

---

## 1. The problem

The session posed five open research problems for a "Kronecker Embedding V2" and asked each student to pick exactly one, prove it by training a model, and ship code and a README. Co-authorship was offered. **Problem 5** was chosen — the instructor named it the most relevant and is personally stuck on it:

> *"Kronecker is forward deterministic. How do I make a reverse of this? If we can do this, then we can get rid of the final head as well! Then we can have a vocab of 1M as well without any issues!"*

The motivating cost, from the lesson itself: a dense input table at V4's shape (131,072 × 8,096) is **1,061,158,912 parameters** and **15.81 GB of AdamW state** — for the two least interesting tensors in the model.

### 1.1 The reframe, which is the contribution

The codec is **already invertible**. In the raw code each byte column `p < L` holds exactly one nonzero entry among `char_dim = 256` rows, because a byte position has exactly one byte value. Z-normalisation is `(x − mean)/std` with a positive scalar `std` — a strictly increasing affine map, which cannot reorder a column. So argmax over the byte-value axis recovers every byte, and the first all-flat column recovers the length.

> **Don't regress the code. Classify the grid.**

What is ill-posed is *regressing* a continuous code vector, because a regression target has no reason to land on the discrete manifold of valid codes. Replacing the `d_model × V` softmax with `pos_dim` independent 257-way classifications (256 byte values + a NONE class carrying the token boundary) makes the head `d_model × 8192` — **independent of V**. The real blocker then becomes conditional independence across byte positions, which is nameable and measurable.

---

## 2. C0 — the codec inverts exactly

| measurement | value |
|---|---:|
| vocabulary | 32,768 |
| `pos_dim` shipped | 32 |
| **exact byte recovery** | **32,768 / 32,768** |
| token-id ceiling | 32,732 (13bp collide) |
| colliding tokens | 43 |
| of which degenerate | 35 (8140bp) |
| longest real token | 95 bytes |

**Byte recovery is exact at every `pos_dim` tested.** The full sweep:

| pos_dim | exact bytes | colliding tokens | rate | degenerate share | truncated |
|---:|---:|---:|---:|---:|---:|
| 4 | 32,768/32,768 | 20,948 | 6393bp | 63bp | 21,048 |
| 8 | 32,768/32,768 | 4,298 | 1312bp | 207bp | 6,425 |
| 12 | 32,768/32,768 | 461 | 141bp | 1410bp | 902 |
| 16 | 32,768/32,768 | 80 | 24bp | 7250bp | 155 |
| 24 | 32,768/32,768 | 54 | 16bp | 8148bp | 63 |
| 32 | 32,768/32,768 | 43 | 13bp | 8140bp | 42 |
| 48 | 32,768/32,768 | 23 | 7bp | 6522bp | 22 |
| 64 | 32,768/32,768 | 6 | 2bp | 5000bp | 9 |
| 96 | 32,768/32,768 | 0 | 0bp | 0bp | 0 |

**Read this honestly.** At the shipped `pos_dim`, 8140bp of colliding tokens are *degenerate* — runs of a single repeated byte (spaces, dashes, box-drawing). The semantically interesting collisions essentially do not exist at this vocabulary size, so the collision ceiling is **not** what makes the problem hard, and a near-zero collision rate must not be read as "solved". It only ever tested the codec's arithmetic.

---

## 3. The metric trap, and the positive control

Bits per byte is the **only** currency in which a 32,768-way softmax and a 32×256 byte grid can be compared — they do not share an output space, so nats-per-token is not even defined between them.

But bits/byte is computed under **teacher forcing**. A head that correctly assigns p=0.5 to "cat" and p=0.5 to "dog" scores *identically* whether it factorises independently or autoregressively, because teacher forcing hands it the correct previous byte either way.

> **Teacher-forced loss is structurally blind to mode mixing** (D29). The crux metrics are therefore computed under **free-running self-decode**.

### 3.1 Proof the metric can see the phenomenon

Before any result that uses the chimera metric, the metric is shown able to detect mode mixing where mode mixing is present **by construction**. Take a context whose true continuation distribution is `cat 0.40 / dot 0.35 / cog 0.25`:

```
pos 0   c = 0.40+0.25 = 0.65   d = 0.35              -> argmax 'c'
pos 1   a = 0.40                o = 0.35+0.25 = 0.60  -> argmax 'o'
pos 2   t = 0.40+0.35 = 0.75   g = 0.25              -> argmax 't'
```

A head modelling each position independently, with **every marginal exactly right**, emits `cot` — a string in none of the three candidates. This is not approximation error; it is what conditional independence *is*.

| | value |
|---|---:|
| gate passed | True |
| ambiguous contexts | 2 |
| chimeras, independent head, ambiguous | **2** |
| chimeras, autoregressive head, ambiguous | **0** |
| chimeras, independent head, deterministic | 0 |

The metric fires exactly where mode mixing exists and nowhere else.

---

## 4. Infrastructure and cost

### 4.1 Acquisition

Round 1 could not obtain a 4-GPU box at all: spot was gone in all five us-east-1 AZs and on-demand was exhausted for every 4-GPU type tried, so it fell back to four single-GPU instances — which made every shard retrain its own copy of the oracle arm (D32). Round 2 hunts across regions for a single box.

| | |
|---|---|
| instance | `g5.12xlarge` — 4× A10G 24 GB, 48 vCPU |
| region / AZ | **us-east-2** / `us-east-2c` |
| market | **spot** |
| price at launch | **$2.8719/hr** |
| spot placement score | 3 |
| instance id | `i-09b818707d77e69c4` |
| tokens/arm the budget bought | **504,505,497** |

Spot capacity had returned. The probe surveyed four 4-GPU types across four regions; `eu-west-1` was cheaper at $2.5760/hr but had **placement score 1** and refused the launch, while `us-east-2` at **score 3** took it on the first attempt. The score predicted the outcome.

| region | type | market | $/hr | score | quota |
|---|---|---|---:|---:|---:|
| eu-west-1 | g5.12xlarge | spot | 2.576 | 1 | 64 |
| us-east-2 | g5.12xlarge | spot | 2.872 | 3 | 64 |
| us-east-1 | g5.12xlarge | spot | 2.919 | 1 | 64 |
| us-west-2 | g5.12xlarge | spot | 3.297 | 1 | 64 |
| us-east-1 | g6e.12xlarge | spot | 3.683 | 1 | 64 |
| us-west-2 | g6e.12xlarge | spot | 4.148 | 1 | 64 |
| us-east-1 | g5.12xlarge | on-demand | 5.672 | 1 | 768 |
| us-west-2 | g5.12xlarge | on-demand | 5.672 | 1 | 768 |

### 4.2 Cost control

The dollar cap is **enforced on the machine, not estimated**. The budget is divided by the price being paid and baked into user-data as `shutdown -h +N` before the instance boots, so a hung job cannot overrun it. Spot is priced with a 1.25× margin because a spot price is not a promise.

| event | deadline | rationale |
|---|---|---|
| launch | 250 min | $15 ceiling at the margined $3.59/hr |
| budget raised to $20 | 298 min | data safety became binding, not cost |
| decoder sweep approved | 400 min | cover a ~90 min sweep plus analysis |
| **spot reclaim** | — | `Server.SpotInstanceTermination`, 42 min early |

| | |
|---|---:|
| billed window | 10:32:21 → 16:28:55 UTC = **5.943 h** |
| price range over the run | $2.8375 – $2.8719/hr |
| **total spend** | **≈ $16.86 – $17.07** |
| authorised ceiling | $20.00 |

The price *fell* during the run (2.8719 → 2.8375), so the 1.25× margin was never needed. us-east-2c was also the cheapest AZ throughout: 2b was $2.9778 and 2a $3.1312.

---

## 5. The corpus

Round 2 needed 504,505,497 tokens per arm against Session 5's 348,416,719 packed — a shortfall. Repetition is **not** a neutral shortcut here: the control arm's top-1 probability *is* the ambiguity axis every claim is read against, so an oracle calibrated on memorised text is round 1's D30 failure wearing a better number.

### 5.1 Supply, measured not claimed

Session 6 had ingested tokens that were never packed. `tools/data_ledger.py` re-counts them off disk rather than trusting the ingest manifest — Session 6's own headline finding was that 13 of 24 reference supply numbers were wrong.

| lane | S5 packed | S6 ingested (new) | combined supply |
|---|---:|---:|---:|
| agentic | 32,635,936 | 0 | 32,635,936 |
| code | 40,514,702 | 118,880,684 | 159,395,386 |
| indic | 60,269,165 | 248,825,391 | 309,094,556 |
| longctx | 53,965,932 | 84,755,916 | 138,721,848 |
| math | 30,673,782 | 0 | 30,673,782 |
| reason | 33,060,941 | 167,669,706 | 200,730,647 |
| stem | 36,825,950 | 120,120,225 | 156,946,175 |
| web | 60,470,311 | 525,996,007 | 586,466,318 |
| **total** | **348,416,719** | **1,266,247,929** | **1,614,664,648** |

### 5.2 The disjointness check, which was not a formality

Both sessions hold a file named `sangraha-verified-kan-0`. Session 5's eval split is the **tail** of each lane's consumed stream, so if its packer had reached that file, appending Session 6's copy would have imported Session 5's *eval* documents into round 2's training set and silently contaminated the indic lane.

Replaying Session 5's document order: it consumed **40,960** indic documents, all from `sangraha-verified-mar-0`, and reached `sangraha-verified-kan-0` **zero times**.

| source | docs Session 5 consumed |
|---|---:|
| `sangraha-verified-kan-0.parquet` | 0 |
| `sangraha-verified-mar-0.parquet` | 40,960 |

Contaminating shard reuses found: **0**. This also independently reconfirms the carried-debt finding that Session 5's indic lane was monolingual Marathi — and means round 2's indic lane contains real Kannada for the first time, verified by decoding the appended region.

### 5.3 The built corpus

`tools/pack_v2.py` produced **600,000,001 tokens** in 108 seconds. Session 5's prefix is byte-identical in all eight lanes; eval splits are copied verbatim so the bits/byte denominator is unchanged across sessions.

| lane | train tokens | eval tokens | eval bytes | chars/token | docs |
|---|---:|---:|---:|---:|---:|
| agentic | 32,635,936 | 2,000,000 | 6,039,484 | 3.313 | 3,584 |
| code | 85,870,445 | 2,000,000 | 4,862,283 | 2.996 | 13,824 |
| indic | 128,805,668 | 2,000,000 | 7,519,149 | 1.433 | 40,960 |
| longctx | 64,402,834 | 2,000,000 | 7,615,955 | 3.749 | 512 |
| math | 30,673,782 | 2,000,000 | 7,289,375 | 3.675 | 14,848 |
| reason | 64,402,834 | 2,000,000 | 5,968,192 | 2.913 | 4,608 |
| stem | 64,402,834 | 2,000,000 | 6,321,752 | 3.191 | 2,048 |
| web | 128,805,668 | 2,000,000 | 8,815,804 | 4.349 | 56,320 |
| **total** | **600,000,001** | | | | |

### 5.4 Epochs under the mixture actually used

`train_kron.py` draws a **flat 1/8 per lane**, deliberately — the mixture is not the variable under test, so holding it flat and identical across arms is what makes a head-to-head comparison a comparison of *heads*.

The first version of the ledger computed demand from Session 5's **corpus shares** instead, and therefore gated a mixture nobody was running (D34). Corrected:

| lane | drawn per arm | supply | epochs | status |
|---|---:|---:|---:|---|
| agentic | 63,063,187 | 32,635,936 | **1.932** | **declared exception** — no Session 6 expansion exists; 32.6M unique is the entire licensed supply |
| code | 63,063,187 | 159,395,386 | **0.396** | ok |
| indic | 63,063,187 | 309,094,556 | **0.204** | ok |
| longctx | 63,063,187 | 138,721,848 | **0.455** | ok |
| math | 63,063,187 | 30,673,782 | **2.056** | **declared exception** — no Session 6 expansion exists; 30.7M unique is the entire licensed supply |
| reason | 63,063,187 | 200,730,647 | **0.314** | ok |
| stem | 63,063,187 | 156,946,175 | **0.402** | ok |
| web | 63,063,187 | 586,466,318 | **0.108** | ok |

Ledger verdict: **PASS**. Two lanes exceed one epoch and both are *declared* exceptions with written reasons — an undeclared repeat fails the gate. The 60,000,000-trunk ceiling (1,200,000,000 tokens) is reachable on this supply.

---

## 6. Model and arm specifications

### 6.1 Rungs

Both rungs read the **same token stream**. Round 1 moved scale and token budget together and could attribute its result to neither.

| rung | layers | heads | d_model | seq_len | trunk params | tokens | tok/param (arm A total) |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 | 4 | 4 | 256 | 512 | 11,602,176 | 504,496,128 | **25.24** |
| R2 | 8 | 8 | 416 | 512 | 30,038,944 | 504,496,128 | **11.55** |
| *(round 1 large, for reference)* | 12 | 12 | 768 | 1024 | 110,119,680 | 45,000,000 | *0.33* |

**The denominator matters and has two defensible choices** (D33). The rungs are *named* for their trunk — the non-vocabulary budget, the only one identical across arms. The tokens/param ratio uses arm A's *total*, because that is what Chinchilla's ~20 is stated on and what round 1 quoted. On the trunk, R1 is 43.48 and R2 is 16.79 tokens/param. The two are not interchangeable.

### 6.2 Arms

| arm | input | output | tied | what it isolates |
|---|---|---|---|---|
| **A** | bpe | vsoftmax | False | control -- Session 5's model, unmodified |
| **B** | kronecker | vsoftmax | False | the input codec alone |
| **C** | bpe | grid | False | the output head alone |
| **D** | kronecker | grid | False | the naive V2 -- independent per-position classification |
| **Dp** | kronecker | grid | False | de-confounds 'E won because it has more parameters' |
| **E** | kronecker | grid_ar | False | the proposed fix -- byte p conditioned on bytes < p |
| **F** | kronecker | grid_latent | False | the instructor's own suggested direction, tested honestly |
| **Dt** | kronecker | grid | True | one matrix serving both directions |

`D′` was dropped for round 2: at `d_model=416` arm E's head is **17× smaller** than arm D's, so "E won because it has more parameters" is not a live confound. `F` (latent + KL, the instructor's own suggested direction) was dropped because round 1 measured 100% hallucination at both scales, confounded with undertraining and not resolvable by a cheaper run.

### 6.3 Measured parameter counts

| run | total params | token-facing | steps | wall (s) | tok/s | L0 observed | L0 expected | gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r1_A` | 19,990,784 | 16,777,216 | 30,792 | 4,332 | 116,467 | 10.40123 | 10.39721 | 4bp |
| `r1_D` | 7,448,832 | 4,202,496 | 30,792 | 2,978 | 169,436 | 24.92118 | 24.72568 | 79bp |
| `r1_Dt` | 5,351,680 | 2,105,344 | 30,792 | 3,192 | 158,028 | 24.22356 | 24.72568 | 203bp |
| `r1_E` | 5,444,352 | 2,198,016 | 30,792 | 4,505 | 111,990 | 24.7515 | 24.72568 | 10bp |
| `r2_A` | 43,670,432 | 27,262,976 | 30,792 | 10,898 | 46,290 | 10.49603 | 10.39721 | 95bp |
| `r2_D` | 23,289,760 | 6,829,056 | 30,792 | 8,795 | 57,361 | 25.14193 | 24.72568 | 168bp |
| `r2_Dt` | 19,881,888 | 3,421,184 | 30,792 | 9,022 | 55,918 | 24.22481 | 24.72568 | 203bp |
| `r2_E` | 19,989,920 | 3,529,216 | 30,792 | 10,369 | 48,656 | 24.69882 | 24.72568 | 11bp |

`L0` is the initial-loss gate: a V-softmax must start at `ln(V)` = 10.39721; a byte head at `E[#scored] · ln(257)` = 24.72568 with E[#scored] = 4.4558. A head starting anywhere else is broken in a way that trains to a plausible-looking but meaningless number.

---

## 7. C1 — is conditional independence the blocker?

**Claim.** The D−E chimera gap concentrates in the ambiguous band and vanishes in the confident band. **Pre-registered refutation:** a *uniform* gap across bands would mean the autoregressive head is simply a better local speller — true, but a different and much less interesting mechanism.

Ambiguity is defined by the control arm's own top-1 probability, split into 10 quantile deciles; the bands are the bottom two and top two.


### 7.1 R1 — **SUPPORTED** (5/8 lanes)

Threshold sources: `measured`. Lanes supporting: agentic, code, indic, reason, stem.

| lane | ambiguous gap | confident gap | threshold | n | supports |
|---|---:|---:|---:|---:|:--:|
| agentic | 1402bp | 55bp | 603bp | 4,915 | **yes** |
| code | 1736bp | 126bp | 502bp | 4,915 | **yes** |
| indic | 2995bp | 26bp | 348bp | 4,915 | **yes** |
| longctx | 3536bp | 988bp | 130bp | 4,915 | no |
| math | 1010bp | 47bp | 2850bp | 4,915 | no |
| reason | 4059bp | 86bp | 276bp | 4,915 | **yes** |
| stem | 2459bp | 63bp | 357bp | 4,915 | **yes** |
| web | 3272bp | 1373bp | 89bp | 4,915 | no |

### 7.2 R2 — **SUPPORTED** (5/8 lanes)

Threshold sources: `measured`. Lanes supporting: agentic, code, indic, reason, stem.

| lane | ambiguous gap | confident gap | threshold | n | supports |
|---|---:|---:|---:|---:|:--:|
| agentic | 1498bp | 14bp | 603bp | 4,915 | **yes** |
| code | 1868bp | 100bp | 502bp | 4,915 | **yes** |
| indic | 2728bp | 10bp | 348bp | 4,915 | **yes** |
| longctx | 3418bp | 669bp | 130bp | 4,915 | no |
| math | 1095bp | 27bp | 2850bp | 4,915 | no |
| reason | 3719bp | 37bp | 276bp | 4,915 | **yes** |
| stem | 2323bp | 16bp | 357bp | 4,915 | **yes** |
| web | 3152bp | 865bp | 89bp | 4,915 | no |

### 7.3 The scale signature — the strongest evidence in the project

| lane | ambiguous R1 | ambiguous R2 | confident R1 | confident R2 | confident change |
|---|---:|---:|---:|---:|---:|
| agentic | 1402bp | 1498bp | 55bp | 14bp | -75% |
| code | 1736bp | 1868bp | 126bp | 100bp | -21% |
| indic | 2995bp | 2728bp | 26bp | 10bp | -62% |
| longctx | 3536bp | 3418bp | 988bp | 669bp | -32% |
| math | 1010bp | 1095bp | 47bp | 27bp | -43% |
| reason | 4059bp | 3719bp | 86bp | 37bp | -57% |
| stem | 2459bp | 2323bp | 63bp | 16bp | -75% |
| web | 3272bp | 3152bp | 1373bp | 865bp | -37% |

| | |
|---|---:|
| mean change, ambiguous band | **-84bp** |
| mean change, confident band | **-128bp** |
| lanes where the confident gap fell | **8/8** |

Across a 2.6× increase in trunk parameters the **ambiguous**-band gap barely moves while the **confident**-band gap falls in every lane. Capacity fixes the easy cases and leaves genuine forks untouched — which is what a *structural* limit predicts and a *capacity* limit does not.

### 7.4 Oracle calibration — D30's gate

Round 1's large run was **inconclusive, not refuted**: at 0.33 tokens/param the control got only **23.6%** of its *confident*-band tokens right (versus 56.96% at the small scale), so the two bands stopped being distinguishable and C1 could not be read at all.

| rung | lane | arm A confident-band exact |
|---|---|---:|
| r1 | agentic | 98.62% |
| r1 | code | 86.82% |
| r1 | indic | 97.19% |
| r1 | longctx | 78.21% |
| r1 | math | 52.58% |
| r1 | reason | 93.65% |
| r1 | stem | 93.94% |
| r1 | web | 71.32% |
| r2 | agentic | 99.17% |
| r2 | code | 90.13% |
| r2 | indic | 98.27% |
| r2 | longctx | 82.61% |
| r2 | math | 49.29% |
| r2 | reason | 95.61% |
| r2 | stem | 95.79% |
| r2 | web | 75.87% |

The oracle is calibrated at both rungs and **better at the larger one**, so the gate passes and the verdict is readable.

---

## 8. C5 — is deleting the head free?

**Claim.** Per lane, arm E's bits/byte is within arm A's seed noise band, *and* E's free-running exact-decode rate is within A's band. The second condition is not redundant: bits/byte is teacher-forced and structurally blind to joint-decode failure (D29), so parity on bits/byte alone is not parity.


**R1 — REFUTED** (1/8 lanes free: math)


**R2 — REFUTED** (1/8 lanes free: math)

### 8.1 Bits per byte, all arms, R2

| lane | A | D | Dt | E | D vs A | Dt vs A | E vs A | E vs D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agentic | 0.5491 | 1.6324 | 1.7043 | 0.9466 | +197.3% | +210.4% | **+72.4%** | -42.0% |
| code | 1.6361 | 2.6634 | 2.6707 | 1.9522 | +62.8% | +63.2% | **+19.3%** | -26.7% |
| indic | 0.7354 | 1.0730 | 1.0657 | 0.7748 | +45.9% | +44.9% | **+5.4%** | -27.8% |
| longctx | 1.3842 | 2.9428 | 2.9564 | 1.8578 | +112.6% | +113.6% | **+34.2%** | -36.9% |
| math | 0.9124 | 0.7125 | 0.7317 | 0.6512 | -21.9% | -19.8% | **-28.6%** | -8.6% |
| reason | 0.9527 | 2.5817 | 2.6126 | 1.3118 | +171.0% | +174.2% | **+37.7%** | -49.2% |
| stem | 1.1991 | 2.6287 | 2.6401 | 1.6519 | +119.2% | +120.2% | **+37.8%** | -37.2% |
| web | 1.3410 | 3.2765 | 3.2920 | 1.9415 | +144.3% | +145.5% | **+44.8%** | -40.7% |
| **mean** | **1.0887** | 2.1889 | 2.2092 | **1.3860** | +101.0% | +102.9% | **+27.3%** | -36.7% |

> **Two averages, and they are not the same number.** The **mean** row above is the ratio of the means: E is +27.3% against A. Averaging the per-lane *percentages* instead gives +27.9% (D +103.9%, Dt +106.5%), because the lanes have different absolute bits/byte and the per-lane form weights each lane equally regardless of scale. Both are reported; §8.2 and §11 use the per-lane form. Quoting one as the other is the denominator error this project keeps making (D33).


Three things this table settles:

1. **The autoregressive head closes two-thirds of the gap.** The naive independent grid costs +101.0%; the AR head costs +27.3%. Conditional independence really was the dominant blocker.
2. **Tying is essentially free** (C6): Dt costs +0.9% against untied D. The lesson's own argument against tying — input wants meaning, output wants discrimination — is about *vocabulary rows*; in the byte basis both directions are the same job.
3. **On `math` the byte head beats the vocabulary softmax**, and the margin grows with scale.

### 8.2 The penalty is stable across scale

| lane | R1 penalty | R2 penalty | shift |
|---|---:|---:|---:|
| math | -18.6% | -28.6% | -10.0 |
| indic | +6.0% | +5.4% | -0.6 |
| code | +22.5% | +19.3% | -3.2 |
| longctx | +36.4% | +34.2% | -2.1 |
| reason | +42.0% | +37.7% | -4.3 |
| stem | +36.5% | +37.8% | +1.2 |
| web | +44.3% | +44.8% | +0.5 |
| agentic | +98.0% | +72.4% | -25.6 |
| **mean** | **+33.4%** | **+27.9%** | -5.5 |

Pearson correlation between the two rungs: **+0.968**. Trebling the model barely moves the ordering.

---

## 9. H1 — pre-registered, and refuted

The per-lane penalty spread was unexplained. Four candidates were tested against all eight lanes at R1:

| candidate explanation | r | verdict |
|---|---:|---|
| bytes per token | -0.197 | falsified |
| training epochs | +0.078 | falsified |
| lane difficulty (arm A's own bpb) | -0.070 | falsified |
| tokenizer efficiency (chars/token) | +0.223 | weak |

Tokenizer efficiency reached **r = +0.857** only after dropping the two 2-epoch lanes *after seeing them*, on a criterion that had just been falsified as a predictor. Convenient, not principled. It was therefore written to `PREREGISTERED_H1.md` with explicit refutation conditions **before R2's numbers existed**, and scored by a tool that permits no exclusions.

| condition | required | R1 | R2 |
|---|---|---|---|
| corr(chars/token, penalty), all 8 lanes | ≥ +0.60 | **+0.223** FAIL | **+0.222** FAIL |
| indic among two lowest penalties | yes | PASS | PASS |
| web among two highest penalties | yes | PASS | PASS |
| **verdict** | | **REFUTED** | **REFUTED** |

Refuted at both rungs with near-identical correlations. The two rank conditions pass, so tokenizer efficiency explains the *extremes* and not the *spread*.

---

## 10. The stop symbol — mostly falsified

**Hypothesis.** Arm A never predicts where a token ends; the tokenizer hands it that. Arm E must emit a stop symbol at position L. If that boundary prediction is a large share of E's nats, part of the penalty is overhead from keeping a tokenizer at the output of a model that no longer needs one.

| lane | stop = % of positions | stop = % of nats | nats per stop | nats per byte |
|---|---:|---:|---:|---:|
| reason | 22.9% | **4.9%** | 0.134 | 0.764 |
| indic | 21.1% | **5.7%** | 0.115 | 0.509 |
| agentic | 27.2% | **6.5%** | 0.211 | 1.141 |
| web | 18.5% | **6.7%** | 0.400 | 1.254 |
| stem | 23.6% | **7.0%** | 0.252 | 1.042 |
| longctx | 22.1% | **7.0%** | 0.344 | 1.296 |
| code | 32.9% | **7.7%** | 0.252 | 1.489 |
| math | 40.1% | **23.2%** | 0.382 | 0.847 |

Mean stop share of nats: **8.6%**. Boundaries are a fifth to two-fifths of E's predictions but only ~6% of its loss in seven of eight lanes — a stop costs 3–6× fewer nats than a real byte. **Deleting the stop buys roughly 28% → 20%, not 28% → 0.**

**The exception explains the math anomaly.** Math is the only lane where the stop is expensive (23.2% of nats) *and* the only lane where E beats A. Its stop is 40.1% of positions, so mean token length is ~1.5 bytes — digits and operators. E makes ~2.5 predictions per token where A makes one and **still wins**. Where the tokenizer's units are arbitrary, byte-level is the right granularity and the extra predictions are worth paying for.

---

## 11. ⭐ Decoder capacity — the finding that overturns §8

Arm E replaces an 8,388,608-parameter vocabulary matrix with an autoregressive byte decoder of about **100,000 parameters**. Adding that AR structure closed two-thirds of the gap. **Nobody asked whether 100K was enough of it.**

A matched four-width sweep at the R1 rung, identical in every other respect:

| decoder width | head params | total params | mean bits/byte | tok/s |
|---:|---:|---:|---:|---:|
| 64 | 100,864 | 5,444,352 | **1.5775** | 111,949 |
| 96 | 175,872 | 5,519,360 | **1.4846** | 96,663 |
| 128 | 267,264 | 5,610,752 | **1.4168** | 88,851 |

All arms trained on **349,995,008 tokens**. The baseline width was *rerun* at this token count rather than borrowed from `r1_E`'s 504,496,128, so the sweep varies exactly one thing.

### 11.1 Per-lane

| lane | w=64 | w=96 | w=128 | gain |
|---|---:|---:|---:|---:|
| agentic | 1.3717 | 1.2601 | 1.1590 | **15.5%** |
| code | 2.2317 | 2.1083 | 2.0565 | **7.9%** |
| indic | 0.8654 | 0.8481 | 0.8373 | **3.2%** |
| longctx | 2.0129 | 1.9122 | 1.8213 | **9.5%** |
| math | 0.7009 | 0.6978 | 0.6933 | **1.1%** |
| reason | 1.5268 | 1.3832 | 1.3065 | **14.4%** |
| stem | 1.8270 | 1.7117 | 1.6109 | **11.8%** |
| web | 2.0839 | 1.9551 | 1.8495 | **11.2%** |
| **mean** | 1.5775 | 1.4846 | 1.4168 | **10.2%** |

**Every lane improves at every step.**

### 11.2 The penalty against arm A

Arm A at the same rung, 504,496,128 tokens, mean bpb **1.1774**:

| decoder width | mean bpb | penalty vs A |
|---:|---:|---:|
| 64 | 1.5775 | **+34.0%** |
| 96 | 1.4846 | **+26.1%** |
| 128 | 1.4168 | **+20.3%** |

*(Arm A trained on the full token budget and the sweep on a shorter one, so these are indicative; the matched comparison is width-to-width above.)*

### 11.3 Capacity explains the per-lane spread that nothing else did

| lane | R2 penalty | gain from widening |
|---|---:|---:|
| agentic | +72.4% | 15.5% |
| web | +44.8% | 11.2% |
| stem | +37.8% | 11.8% |
| reason | +37.7% | 14.4% |
| longctx | +34.2% | 9.5% |
| code | +19.3% | 7.9% |
| indic | +5.4% | 3.2% |
| math | -28.6% | 1.1% |

**corr(per-lane penalty, gain from widening) = +0.936**, across all eight lanes with no exclusions — against bytes/token (−0.197), epochs (+0.078), lane difficulty (−0.070) and tokenizer efficiency (+0.223).

**The lanes where the byte head does worst are exactly the lanes where it is most capacity-starved.** The per-lane spread was never a property of the data. It looked immovable under scaling because every scaling experiment added capacity to the *trunk* while the bottleneck sat in the *head*.

### 11.4 Parameter efficiency

| lever | params added | penalty points bought | params per point |
|---|---:|---:|---:|
| 2.6× the whole trunk (R1→R2) | 18,436,768 | 5.5 | 3,352,140 |
| decoder width 64 → 96 | 75,008 | 7.9 | 9,495 |
| decoder width 64 → 128 | 166,400 | 13.7 | 12,146 |

Roughly **two orders of magnitude more parameter-efficient**, and the head stays vocabulary-independent so the saving at large V is untouched.

---

## 12. C4 — the payoff, which is arithmetic

The byte head is `d_model × 8192`, and the input projection `Linear(D, d_model)` and the byte head `Linear(d_model, D)` are **exact transposes**, so one matrix serves both directions. At `d_model = 8,096`:

| vocab | dense untied pair | AdamW | tied byte basis | AdamW | reduction |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 530.6M | 7.91 GB | 66.6M | 0.99 GB | **7.97×** |
| 131,072 | 2122.3M | 31.62 GB | 66.6M | 0.99 GB | **31.88×** |
| 1,000,000 | 16192.0M | 241.28 GB | 66.6M | 0.99 GB | **243.19×** |

At a 1M vocabulary the dense pair needs **241 GB of optimizer state** — it fits on no single accelerator. This is unconditional on C1 or C5.

### 12.1 The fourth cost axis — memory at run time

The parameter saving is paid once. The output head also materialises a **logits tensor every step**. Measured memory budget at the R2 shape (batch 32 × seq 512, fp32):

| configuration | optimizer state | activations | logits (×2) | total | fits 22.5 GB? |
|---|---:|---:|---:|---:|:--:|
| arm A, V=32,768 | 0.65 GB | 2.61 GB | 2.00 GB | **7.86 GB** | yes |
| arm E, byte grid | 0.30 GB | 2.61 GB | 0.50 GB | **4.51 GB** | yes |
| arm A, V=131,072 | 1.26 GB | 2.61 GB | 8.00 GB | **20.47 GB** | barely |
| arm E, V=131,072 | 0.30 GB | 2.61 GB | 0.50 GB | **4.51 GB** | yes |
| arm A, V=1,000,000 | 6.65 GB | 2.61 GB | 61.04 GB | **131.93 GB** | **no** |
| arm E, V=1,000,000 | 0.30 GB | 2.61 GB | 0.50 GB | **4.51 GB** | yes |

**Arm E is flat at 4.51 GB across all three vocabularies** — not smaller, *unchanged*. Nothing in its memory profile has a `V` in it. And at V=1M the dominant term is not parameters (6.65 GB) but the **logits activation, 61 GB materialised twice**. The parameter table says 243×; the memory table says the difference between needing model parallelism and running on one card.

---

## 13. Performance analysis

Training precision is **fp32** — there is no `autocast` in `train_kron.py` and PyTorch leaves `matmul.allow_tf32` off by default, so no tensor core is engaged.

| A10G peak | TFLOP/s |
|---|---:|
| fp32 | 31.5 |
| tf32 | 62.5 |
| bf16 | 125.0 |
| memory bandwidth | 600.0 GB/s |

### 13.1 MFU, measured against the right denominator

| arm | tok/s | TFLOP/s | vs fp32 peak | vs bf16 peak | logits GB/step | % peak BW |
|---|---:|---:|---:|---:|---:|---:|
| A | 116,467 | 14.70 | **46.7%** | 11.8% | 2.00 | 7.1% |
| D | 169,436 | 15.00 | **47.6%** | 12.0% | 0.50 | 2.6% |
| Dt | 158,028 | 12.00 | **38.1%** | 9.6% | 0.50 | 2.4% |
| E | 111,990 | 8.59 | **27.3%** | 6.9% | 0.50 | 1.7% |

`nvidia-smi`'s `utilization.gpu` read **96–100%** throughout, which looks like a saturated device. It reports the fraction of sample time with at least one kernel resident — not the fraction of math units in use.

### 13.2 The device is compute-bound, not kernel-starved

GEMM shapes per layer at batch 32 × seq 512 (M = 16,384 rows):

| GEMM | M × K × N | arithmetic intensity | 128×128 output tiles | fills 80 SMs? |
|---|---|---:|---:|:--:|
| qkv | 16,384 × 256 × 768 | 94.9 FLOP/B | 768 | yes |
| attn_out | 16,384 × 256 × 256 | 63.5 FLOP/B | 256 | yes |
| mlp_in | 16,384 × 256 × 1,408 | 106.9 FLOP/B | 1,408 | yes |
| mlp_out | 16,384 × 704 × 256 | 92.8 FLOP/B | 256 | yes |
| head (arm A) | 16,384 × 256 × 32,768 | 125.1 FLOP/B | 32,768 | yes |

Machine balance: fp32 52, tf32 104, bf16 208 FLOP/byte. Every trunk GEMM clears the fp32 balance and produces hundreds to tens of thousands of tiles against 80 SMs, so the kernels are neither too small nor memory-bound.

**The lever is precision, not batch size.** `B·T` already fills the SM array, so widening it buys ~5%. TF32 is one line and doubles the peak; bf16 autocast quadruples it. Neither was used, deliberately — changing arithmetic mid-experiment would have added a second difference between rungs.

---

## 14. Errors found and corrected

All were found by checking rather than by anything failing. Recorded as D33–D36 in the workspace decision log.

### 14.1 MFU quoted against a precision the code never used (D33b)

Round 1's shipped README divided achieved FLOP/s by the **bf16 tensor-core peak** while training in fp32. Its "6.0–13.2% MFU" is **23.7–52.5%** against the precision actually used. The conclusion inverts with it: from *"saturating neither compute nor memory — many small latency-bound kernels"* to **compute-bound at about half saturation**. The throughput measurement was never wrong; the denominator was.

### 14.2 tokens/parameter on two different denominators (D33a)

Round 1's README used arm A's *total* parameters; the round-2 plan used *trunk*; they were compared directly. R2 is 11.55 tok/param on the comparable denominator and 16.79 on the trunk. Both are now printed and labelled, and the generator refuses to swap them.

### 14.3 The ledger gated a mixture nobody ran (D34)

`data_ledger.py` computed per-lane epochs from Session 5's **corpus shares** while `train_kron.py` draws a **flat 1/8 per lane**. Every lane read ≤1.0 epochs when `math` was really at 2.06 and `agentic` at 1.93. The ledger now does `from kron.train_kron import FLAT` so the two cannot diverge, reads its token budget from the hunt artifact, and treats a repeated lane as a **declared** exception with a written reason.

### 14.4 `pgrep -f` without `--` (D36)

A pattern beginning with `--` is parsed as an option, so pgrep finds nothing, prints nothing, and an "is it already running?" check answers **no**. That let `--stage r2` launch duplicate copies of two arms already training on a paid box. Unanchored, `--out r2_D` also matches `--out r2_Dt`. **Third prefix-matching bug in one session** — the data ledger flagged `stack-smol-xl-java` against `stack-smol-xl-javascript` the same day.

### 14.5 Values that silently fell back to constants (D35)

| value | what it did | fix |
|---|---|---|
| `thresh_bp = round((band or 5.0) * 100)` | substituted a hardcoded 5% when no noise artifact existed — round 2 buys no seeds, so every lane would have been judged against a constant, indistinguishable in the output from a measurement | each lane records `threshold_source: measured / borrowed / DEFAULT`; a DEFAULT lane cannot support a claim |
| completion watcher's deadline | read once at startup, so a later extension was invisible and the analysis floor sat 3 min after the last arm was due | re-read every iteration |
| dashboard hourly rate | defaulted to round 1's $1.006/hr g5.xlarge against a $2.872 box, understating spend 2.85× | reads the price actually paid from the hunt artifact |
| check-in spend | derived from a deadline countdown, so changing the deadline corrupted it | derived from the instance's launch time |
### 14.6 `gather()` returned nothing for the round-2 bundle layout

Round 1 sharded across four boxes so `collect` produced `<root>/shardN/output/`; round 2 is one box and produces `<root>/output/`. `gather()` knew only the first shape, so the local fallback found zero checkpoints — and an analysis with zero checkpoints does not raise, it writes a file with no verdict. Both shapes are now detected and an empty bundle raises.

### 14.7 Operational incidents

- **The duplicate arms were not the dangerous part.** Killing `run_protocol`'s children would have made it exit, and user-data's next lines are `analyze.py` then `shutdown -h now` — the box would have powered off with four arms still training. The user-data parent was killed first; its S3 syncer and spot watcher survive reparented to init, and a detached `finisher.sh` replaced the completion logic.

- **Filling idle GPUs with the wrong work gains nothing.** Two cards fell idle at the R1 stage barrier. Makespan is set by the longest job, so filling them with the two *short* arms would have changed nothing; starting the two *long* arms early moved the finish from 20:09 to 19:57. The arms are independent models — nothing required `r2_E` to wait for `r1_E`.

---

## 15. The spot reclaim

At 16:28:55 UTC AWS reclaimed the instance — `Server.SpotInstanceTermination` — **42 minutes before the scheduled shutdown**, with the fourth sweep arm at 87% (step 18,550 of 21,362).

**Nothing was lost.** Three protections, all built earlier the same evening:

| protection | what it did |
|---|---|
| 120 s S3 syncer | every completed artifact was already in S3 |
| spot-interruption watcher | polls IMDS `/spot/instance-action`, force-syncs on the two-minute warning |
| **milestone checkpoints at 25/50/75%** | keyed on **step**, not wall-clock — arms run at different speeds, so only step alignment leaves a set that can still be compared |

| | |
|---|---:|
| S3 objects | 67 |
| local files | 67 |
| parity | **exact match** |
| total size | 2.2 GB |

The reclaim cost the fourth point of the capacity curve at full training. `sw_E192` retains checkpoints at steps 5,340 / 10,681 / 16,021, so a complete four-point curve is still recoverable at matched-but-shorter training with one GPU pass.

---

## 16. Conclusions

### 16.1 What was established

1. **The codec was always invertible** — 32,768/32,768 exact byte recovery at every `pos_dim` from 4 to 96. There was no inversion bug to fix. The ill-posed thing is *regressing* a continuous code.

2. **C1 supported at both rungs, in the same five lanes** — agentic, code, indic, reason, stem. Round 1 had 5/8 small and 0/8 large, inconclusive because the oracle collapsed. The mechanism evidence is stronger than the headcount: across a 2.6× size change the ambiguous-band gap barely moves while the confident-band gap falls in 8/8 lanes.

3. **C4 is unconditional arithmetic** — 243.19× at a 1M vocabulary, 241.28 GB of optimizer state down to 0.99 GB, plus a memory profile flat in V where the dense pair needs 132 GB.

4. **Tying is essentially free in the byte basis** (C6), which answers the lesson's own argument against tying — that argument is about vocabulary rows.

5. ⭐ **The residual cost is decoder capacity, not a property of the data.** corr(penalty, capacity gain) = +0.936 across all eight lanes with no exclusions, against four earlier candidates that all failed at |r| ≤ 0.22.

### 16.2 What was refuted

- **C5 as originally stated** — head removal is not free. At the shipped decoder width it costs ~28% bits/byte.

- **H1**, pre-registered and refuted at both rungs by its own criterion.

- **The stop-symbol hypothesis**, mostly — boundaries are ~6% of the byte head's loss, worth ~8 points of the penalty, not 28.

- **My own round-2 conclusion** that the penalty is a property of the data. The sweep overturned it within the hour.

### 16.3 The answer to the instructor's question

> *"How do I make a reverse of this? … then we can get rid of the final head as well!"*

**The reverse already exists** — the codec inverts exactly, and always did. The head can be deleted. What it costs is now a measured number rather than a hope:

| decoder width | head params | penalty vs vocabulary softmax |
|---:|---:|---:|
| 64 | 100,864 | **+34.0%** |
| 96 | 175,872 | **+26.1%** |
| 128 | 267,264 | **+20.3%** |

…and it is **still falling** at the widest measured point, for a decoder that remains 31× smaller than the matrix it replaces and completely independent of vocabulary size. The saturation point is unmeasured, and that is the next experiment.

---

## 17. What is owed

| item | status |
|---|---|
| decoder capacity saturation point | **unmeasured** — the curve is still falling at width 128; widths 192/256/384 would find it (~$5, ~90 min) |
| `sw_E192` at full training | lost to the reclaim at 87%; recoverable at 75% from milestone checkpoints with one GPU pass |
| seeds at scale | none bought in round 2; thresholds are round 1's 3-seed bands, labelled `borrowed` in every record that uses them |
| precision | ~4× left on the table, deliberately — changing arithmetic mid-experiment would have added a second difference between rungs |
| profiler run | the bandwidth figure counts logits traffic only and is a floor; settling whether this is bandwidth-limited needs Nsight measuring achieved GB/s |
| `agentic` anomaly | worst lane (+72.4%) and the only masked one (19.2% supervised). Byte modelling plausibly needs more signal per token than token modelling, which masking cuts. Untestable here: n=1 masked lane |
---

## 18. Reproduction

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch numpy tokenizers pytest pyarrow zstandard

python src/kron/preflight.py           # C0 gates + pos_dim collision sweep (CPU, seconds)
python src/kron/positive_control.py    # proves the chimera metric can see mode mixing
python -m pytest tests/ -q             # 24 invariants

python tools/data_ledger.py            # supply, disjointness, epoch gate — refuses if short
python tools/pack_v2.py                # builds the 600M-token corpus from the ledger

python tools/hunt.py probe --budget 20 # free: prices, placement scores, quotas
python tools/hunt.py hunt --yes --budget 20
python tools/dash.py                   # http://127.0.0.1:8088
python tools/gpu.py collect --prefix r2
python tools/analyze.py --from-collected output/gpu_r2
python tools/score_h1.py && python tools/score_sweep.py
python tools/build_readme.py && python tools/build_webapp.py && python tools/build_report.py
```

### 18.1 Data

`s3://era-v5-s7-kron-862411605323` (us-east-1)

| prefix | contents |
|---|---|
| `artifacts/r2/output/` | round 2: checkpoints, milestones, per-arm metrics, analysis |
| `artifacts/shard0–3/` | round 1's four shards |
| `packed_v2/` | the 600M-token corpus (1.18 GiB, 19 objects) |
| `packed/` | Session 5's original corpus |
| `code.tar`, `patch/` | code bundle and mid-run patches |

Local mirror: `output/gpu_r2/` — 67 files, 2.2 GB.

