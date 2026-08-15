# Session 7 round 2 — can the reverse book actually be removed?

Round 1 established the reframe and the arithmetic. It could not establish the thing the
instructor would actually have to believe to delete his output head: **that a
byte-shaped head costs nothing at a size where the model is properly trained.** The 124M
run failed to test it (0.33 tokens/param, oracle collapsed, D30). This round fixes the
training axis instead of the parameter axis, and stops at 30M.

## What changed from round 1

| | round 1 | round 2 |
|---|---|---|
| Question | C1: is conditional independence the blocker? | **C5: is head removal free?** C1 is now the mechanism, not the headline |
| Rungs | 11.6M @ 2.0 tok/param → 124M @ 0.33 | **11.6M and 30.0M, both @ the same 600M tokens** |
| Sizing axis | parameters | **tokens/param** (params were never what broke) |
| Topology | 4 boxes, 1 GPU each, arm A retrained 4× | **one 4-GPU box**, arm A trained once, shared on local disk |
| Arms | A B C D D′ E F Dt | **A D E Dt** |

Both rungs read the **same 600M-token stream**, so the only difference between them is
parameter count. That is a clean scaling statement; round 1 changed both axes at once and
could not attribute the result to either.

## Rungs

Sizing is by **trunk parameters** — the only tensor budget that is identical across arms —
which is also the denominator the round-1 record already uses ("11.6M", "124M").

| rung | layers/heads/d_model | trunk | tokens | tok/param | arm A total | arm E total |
|---|---|---|---|---|---|---|
| R1 | 4 / 4 / 256 | 11.6M | 600M | 51.7 | 20.0M | 5.4M |
| R2 | **8 / 8 / 416** | **30.0M** | 600M | **20.0** | 43.7M | 20.0M |

R2 at 20.0 tokens/param is Chinchilla-optimal. R1 at the same token count is deliberately
*over*-fed: it is the control that isolates training adequacy at the size where C1 already
showed its signature, and it is cheap enough to act as an abort gate for R2.

Ceiling, unused: the corpus supports ~60M trunk at 20 tok/param with no repetition. That is
the stated maximum and it is reachable, but nothing in the plan needs it.

## Arms — four, because four GPUs

With one arm per GPU the wall clock is set by the slowest arm, not by the count, so the
fourth slot is free. All four run at both rungs.

| arm | input | output | why it is in the run |
|---|---|---|---|
| **A** | BPE table | V-softmax | control, **and the oracle** that defines the ambiguity axis |
| **D** | Kronecker | byte grid, independent | the naive removal — the arm expected to mode-mix |
| **E** | Kronecker | AR byte decoder | the proposed fix |
| **Dt** | Kronecker | byte grid **tied** to the input projection | the minimum-parameter configuration; C4's 243× has never been trained, only computed |

**D′ is dropped, and the parameter table is why.** D′ existed to de-confound "E won because
it has more parameters." At d_model=416 the measured head sizes are D `416×8224 = 3.42M`
against E `≈200K`. E's head is **17× smaller** than D's. If E wins it cannot be a capacity
story, so the confound D′ was built to rule out does not exist at this scale.

**There is no tied AR arm, and none is needed.** `ARByteHead` has no `tied_projection` and
does not want one: its final projection is `Linear(64, 257)`, not `d_model × 8192`, so it is
*already* vocabulary-independent. E collects the same C4 win as Dt by being small rather than
by being shared. Tying is a second, smaller economy — worth one arm, not a redesign.

## Claims

**C5 (new, the headline) — deleting the vocabulary head is free at 20 tok/param.**
Supported iff, per lane: E's bits/byte is within arm A's seed noise band, *and* E's
free-running exact-decode rate is within A's band. Refuted if either gap exceeds noise in
≥3 of 8 lanes.

**C1 (mechanism, carried forward) —** the D−E chimera gap concentrates in the ambiguous
band and vanishes in the confident band. Same pre-registered refutation as round 1: a
*uniform* gap across bands means E is a better speller, not a disambiguator.

**C6 (cheap, new) — tying costs nothing in the byte basis.** Dt within noise of D on
bits/byte. This is the lesson's own anti-tying argument tested where it was claimed not to
apply.

**Gate before any of the above is read: the oracle must be calibrated.** Arm A's
confident-decile exact rate must exceed the 56.96% it reached in round 1's small run. Below
that, the ambiguity axis is not trustworthy and the run reports inconclusive rather than a
verdict (D30). This is checked at the R1 rung first, for ~$8, before R2 is launched.

## Topology — one box, and the oracle stops being duplicated

Single instance, four independent single-GPU processes via `CUDA_VISIBLE_DEVICES`. No DDP,
nothing to synchronise — the arms are genuinely separate models.

This is what fixes D32's second half. Round 1 sharded across four boxes and each shard
retrained its own arm A, wasting three runs of ~44 min. On one box the oracle is trained
once and the other three arms read it off the local filesystem.

Acquisition is **backoff-and-retry across regions for a single large instance**, never a
split across smaller ones:

- type ladder: `g5.12xlarge` → `g6e.12xlarge` → `g5.24xlarge` → `g6.12xlarge`
- region ladder: `us-east-1` → `us-west-2` → `us-east-2` → `eu-west-1`
- on-demand first (round 1 proved 4-GPU spot is a fiction in this account's regions)
- exponential backoff with jitter, indefinite retry, single-instance invariant asserted

Cross-region reads of the staged corpus cost ~$0.02/GB — under $0.10 at 3.2 GB, so region
is chosen purely on availability.

## Waves

| wave | rung | jobs | h | purpose |
|---|---|---|---|---|
| W1 | 11.6M | A, D, E, Dt (seed 1) | 1.44 | oracle-calibration gate; abort point |
| W2 | 30.0M | A, D, E, Dt (seed 1) | 3.23 | the headline |
| W3 | 30.0M | D, E (seeds 2, 3) | 3.23 | the noise band at scale — round 1's owed item |

W3 pays the "seeds at scale" debt: round 1's large run had one seed and borrowed its noise
band from the small runs, which is exactly the kind of borrowed denominator this workspace
keeps getting bitten by.

**One measurement can collapse W2 and W3.** Round 1 measured 6.0–13.2% MFU at 96–98%
reported GPU utilisation — many small latency-bound kernels, with math units mostly idle. If
that is right, two training processes per GPU should give well above 1× aggregate
throughput. Eight jobs on four GPUs would then finish in ~4 h instead of 6.5. This is
measured on-box over ~5 minutes before committing, not assumed — the same claim was
retracted once already for batch size.

## Cost

At `g5.12xlarge` on-demand us-east-1, $5.672/hr:

| scope | GPU h | + setup | est. |
|---|---|---|---|
| W1 only (gate) | 1.44 | 0.6 | **$11.6** |
| W1 + W2 | 4.67 | 0.6 | **$29.9** |
| W1 + W2 + W3 | 7.90 | 0.6 | **$48.2** |
| same, if co-location works | ~5.4 | 0.6 | **~$34** |

Throughput model is `tok/s = C · trunk^-0.853`, fitted on round 1's two measured points
(116k tok/s at 11.6M, 17k at 110.1M) and re-measured on-box at step 20, with an abort if it
is off by more than 2×.

## Data — the gate this plan hangs on

600M tokens/arm against 348.4M packed is a **1.72× shortfall**, and repeating data is not a
neutral shortcut here: repetition inflates the oracle's confidence on text it has already
seen, which corrupts the exact axis C1 and C5 are read against. Round 1's failure was an
uncalibrated oracle; a repeated corpus is a differently-broken oracle.

Session 6 ingested **1,266,247,929 further tokens** that were never packed.
`tools/data_ledger.py` re-counted them off disk rather than trusting the ingest manifest,
and the manifest checked out. Combined supply is **1,614,664,648**.

### What the ledger found — `output/data_ledger.json`, verdict **PASS**

| lane | S5 packed | S6 new | allocated @600M | epochs |
|---|---:|---:|---:|---:|
| web | 60,470,311 | 525,996,007 | 128,805,668 | 0.220 |
| code | 40,514,702 | 118,880,684 | 85,870,445 | 0.539 |
| math | 30,673,782 | 0 | 30,673,782 | **1.000** |
| stem | 36,825,950 | 120,120,225 | 64,402,834 | 0.410 |
| reason | 33,060,941 | 167,669,706 | 64,402,834 | 0.321 |
| longctx | 53,965,932 | 84,755,916 | 64,402,834 | 0.464 |
| indic | 60,269,165 | 248,825,391 | 128,805,668 | 0.417 |
| agentic | 32,635,936 | 0 | 32,635,936 | **1.000** |

`math` and `agentic` have no expansion and sit at exactly 1.000 epochs — every unique token
used once, zero headroom. Any budget above 600M/arm gives those two lanes a smaller share,
not a second pass. The 60M-trunk ceiling (1.2B tokens) is **reachable** on this supply, with
math and agentic falling to ~2.6% each.

**The disjointness check was not a formality.** Both sessions have a file named
`sangraha-verified-kan-0`, which would have put Session 5's indic *eval* documents into
round 2's train set. Replaying Session 5's document order shows its packer consumed all
40,960 of its indic documents from `mar-0` and reached kan-0 **zero times** — so Session 6's
Kannada is entirely new supply. That independently reconfirms the carried-debt finding that
S5's indic lane is monolingual Marathi, and it means the round-2 indic lane contains real
Kannada for the first time (verified by decoding the appended region).

## Order of operations

1. ✅ `tools/data_ledger.py` — inventory, disjointness proof, supply-capped mixture, epoch
   gate. **PASS.** Its output is where the run protocol reads its token budget from; no
   token count is typed by hand (D19).
2. ✅ `tools/pack_v2.py` — 600,000,001 tokens in 108 s, **1.12 GiB**. Session 5's prefix is
   byte-identical in all 8 lanes; eval splits copied verbatim so the bits/byte denominator
   is unchanged; all ids in range; appended regions decode to sane text. 19/19 tests pass.
3. Stage to S3 us-east-1; measure upload throughput.
4. Rehearse the box layout locally — round 1 lost $0.67 to a path bug that only appears in
   the flattened bundle. `analyze.py` still keys its diagnostics off the job-name prefixes
   `small_`/`large_`; the round-2 job names have to be wired through it before launch.
5. Acquire one instance with the backoff ladder. Gates on box: 4 GPUs visible, bf16
   forward/backward, `L0 == ln(V)`, tok/s within 2× of estimate.
6. W1 → read the oracle-calibration gate → W2 → W3.
7. Collect, analyse, regenerate README and webapp from artifacts.

---

# What actually happened

The plan above is the plan. This is the record of where reality diverged from it, written
during the run rather than reconstructed after.

## The run as launched

| | planned | actual |
|---|---|---|
| instance | one 4-GPU box, backoff across regions | **g5.12xlarge spot, us-east-2, $2.872/hr** |
| acquisition | expected on-demand; round 1 found no 4-GPU spot anywhere | spot was **available again**; eu-west-1 (placement score 1) refused, us-east-2 (score 3) took it first try |
| tokens/arm | 600M | **504,505,497** — set by the dollar budget at the price paid, not chosen |
| deadline | 250 min ($15 cap) | extended to **298 min** once the budget rose to $20 and data safety, not cost, became binding |
| batch | R1 32, R2 16 | **32 at both rungs** — a second difference between rungs was a design error, caught before R2 started |

## Corrections to numbers this plan states

**tokens/parameter has two denominators and this plan used the wrong one for comparison.**
Round 1's README quotes the ratio against arm A's *total* parameters. The rungs are *named*
for their trunk. Both are legitimate; they are not interchangeable, and the plan compared
trunk-based figures against round 1's total-based 0.33.

| | tokens | arm A total | tok/param (comparable) | tok/param (trunk) |
|---|---:|---:|---:|---:|
| round 1 small | 40M | 20.0M | 2.00 | 3.45 |
| round 1 large | 45M | 135.3M | **0.33** | 0.41 |
| R1 | 504.5M | 20.0M | **25.2** | 43.5 |
| R2 | 504.5M | 43.7M | **11.5** | 16.8 |

So R2 is **35× better fed** than the run that was inconclusive, not the 51× first claimed,
and it sits *below* Chinchilla's ~20 rather than near it.

**Two lanes repeat, and the ledger originally could not see it.** The gate computed demand
from Session 5's corpus shares while `train_kron` draws a flat 1/8 per lane. Under the
mixture actually used, `math` reads **2.056 epochs** and `agentic` **1.932**; the other six
sit at 0.11–0.46. Both are now *declared* exceptions with written reasons — no Session 6
expansion exists for either lane — and an undeclared repeat fails the gate. The ledger
imports `FLAT` from the trainer rather than restating it, so the two cannot diverge again.

**MFU in round 1's README is quoted against a precision the runs do not use.** There is no
`autocast` in `train_kron` and PyTorch leaves `matmul.allow_tf32` off, so training is plain
fp32 — peak 31.5 TFLOP/s, not bf16's 125. Round 1's "6.0–13.2% MFU" is **23.7–52.5%**
against the precision it ran in. The device is compute-bound at about half saturation, not
starved on kernel size: every trunk GEMM produces 256–32,768 output tiles against 80 SMs and
every arithmetic intensity clears the fp32 machine balance of 52 FLOP/byte.

## Operational incidents

**Duplicate arms launched on a paid box.** `pgrep -f` with a pattern beginning `--` needs a
`--` separator or it parses the pattern as an option, finds nothing, and answers "not
running". The idempotency check therefore passed and `--stage r2` started second copies of
two arms already training. Caught within two minutes by a process count; duplicates killed.

**The dangerous part was not the duplicates.** Killing `run_protocol`'s children would have
made it exit, and user-data's next lines are `analyze.py` then `shutdown -h now` — the box
would have powered off with four arms still training. The user-data parent was killed first;
its two backgrounded subshells (the 120 s S3 syncer and the spot-reclaim watcher) survive
reparented to init, and a detached `finisher.sh` replaces the completion logic. It never
calls `shutdown` itself: one shutdown path is enough, and the systemd timer is the cost cap.

**Idle GPUs were filled with the wrong work first.** Two cards fell idle at the r1 barrier.
Filling them with the two *short* r2 arms gains nothing — makespan is set by the longest
job, so the long arms must go first. Starting `r2_E` and `r2_A` early moved the finish from
20:09 to 19:57. The arms are independent models; nothing required `r2_E` to wait for `r1_E`.
