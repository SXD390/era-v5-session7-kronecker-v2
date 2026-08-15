# Pre-registration: H1, the tokenizer-efficiency hypothesis

**Written 2026-08-15, with R1 complete and R2 at ~70%. The R2 numbers that would test this
did not exist when this was written**, and that is the point — the correlation below was
found by exploring R1 and would be worthless as evidence if fitted again on R2.

## The observation that prompted it

At the R1 rung (11.6M trunk, 504.5M tokens), arm E's bits/byte penalty against arm A
varies enormously by lane: **+98.0%** on agentic down to **−18.6%** on math. Four
candidate explanations were tested against all eight lanes:

| candidate | r | verdict |
|---|---:|---|
| bytes per token | −0.197 | falsified |
| training epochs | +0.078 | falsified |
| lane difficulty (arm A's own bpb) | −0.070 | falsified |
| tokenizer efficiency (chars/token) | +0.223 | weak |

With all eight lanes **nothing explains the spread**. Dropping the two lanes that train at
~2 epochs (math, agentic) lifts tokenizer efficiency to **r = +0.857** — but that is 2 of 8
points removed after seeing them, on a criterion (epochs) that had just been falsified as a
predictor. Convenient, not principled. It is a hypothesis, not a result.

## H1, stated so it can fail

> **The byte head's bits/byte penalty scales with how much compression the tokenizer is
> already extracting.** Where BPE packs many characters into a token, arm A gets a large
> per-decision advantage and E must spend several byte decisions to match it. Where BPE is
> inefficient, A's advantage shrinks and E approaches parity.

**Prediction for R2** (30.0M trunk, same 504.5M tokens, eight fresh lane-points):

1. `corr(chars_per_token, E-penalty)` over **all eight lanes** is **≥ +0.60**.
2. `indic` (1.433 chars/token, the least efficient lane) is among the **two lowest**
   penalties.
3. `web` (4.349, the most efficient) is among the **two highest**.

**H1 is refuted if** the all-eight correlation is below +0.60, or if indic and web do not
sit at opposite ends. No exclusions are permitted when scoring this — if the two 2-epoch
lanes have to be dropped again to make it work, it has failed.

## Why it would matter if it survives

It would say the byte head is cheapest exactly where tokenizers are worst — which is
low-resource scripts. That connects Problem 5 directly to S3's India-first argument (D13)
by a route nobody planned: deleting the vocabulary head is not merely a memory win at large
`V`, it is *differentially* cheap for the languages a 32k-BPE serves badly.

It would also predict the opposite of the obvious intuition. "Byte heads need more
decisions per token, so they should suffer most where tokens are long" is the
bytes-per-token hypothesis — and that one is already falsified at r = −0.197.
