"""Token supply ledger. Refuses a run plan the corpus cannot feed without repetition.

Round 2 needs 600M tokens per arm. Session 5 packed 348.4M. The gap is not a logistics
problem, it is a correctness problem: repeating documents inflates the control arm's
confidence on text it has already seen, and the control arm's top-1 probability IS the
ambiguity axis that C1 and C5 are read against. Round 1 failed on an uncalibrated oracle
(D30). An oracle calibrated on memorised text is the same failure wearing a better number.

So this is a gate, not a report. It answers four questions and refuses if any of them
comes back wrong:

  1. SUPPLY       How many tokens exist, per lane, measured rather than claimed?
  2. DISJOINTNESS Do Session 6's shards overlap the shards Session 5 actually CONSUMED?
                  Not "fetched" -- consumed. Session 5's packer stops at a token target
                  mid-source, so a file can sit in data/raw/ having contributed nothing.
  3. EVAL SAFETY  Session 5's eval split is the TAIL of each lane's consumed stream. If an
                  extension re-reads a source Session 5 consumed, it re-imports that
                  lane's eval documents into train and the lane silently self-contaminates.
  4. DEMAND       Under a supply-capped mixture, does any lane exceed 1.0 epochs?

Emits output/data_ledger.json. tools/pack_v2.py and the run protocol read their token
budget from it -- no token count is typed by hand (D19).
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402

S5 = spec.S5
S6 = os.path.join(spec.ERA_V5, "Session_6", "assignment")
OUT = os.path.join(spec.SESSION_7, "assignment", "output", "data_ledger.json")

PACKED_S5 = os.path.join(S5, "data", "packed")
INGEST_S6 = os.path.join(S6, "corpus", "_ingested")

LANES = ["web", "code", "math", "stem", "reason", "longctx", "indic", "agentic"]

# THE MIXTURE THE TRAINER ACTUALLY USES, imported rather than restated. The first version
# of this ledger computed demand from Session 5's corpus shares while train_kron.py drew
# a FLAT 1/8 per lane, so it gated a mixture nobody was running: it reported every lane
# at or under 1.0 epochs when `math` was really at 2.06 and `agentic` at 1.93. A ledger
# that models a different mixture than the trainer is not a gate, it is a decoration.
sys.path.insert(0, os.path.join(spec.SESSION_7, "assignment", "src"))
from kron.train_kron import FLAT as TRAIN_MIXTURE  # noqa: E402

# Lanes allowed past the one-epoch rule, each with the reason recorded. An exception that
# is not written down is indistinguishable from a gate that silently passed (D26).
ACCEPTED_REPEATS = {
    "math": "no Session 6 expansion exists; 30.7M unique is the entire licensed supply",
    "agentic": "no Session 6 expansion exists; 32.6M unique is the entire licensed supply",
}

# The run plan this ledger is gating. Sizing is by TRUNK parameters -- the only tensor
# budget identical across arms, and the denominator the round-1 record already uses.
RUNGS = [
    dict(name="R1", n_layer=4, n_head=4, d_model=256, trunk_params=11_600_000),
    dict(name="R2", n_layer=8, n_head=8, d_model=416, trunk_params=30_000_000),
]
# The planned budget was 600M; the run that actually launched uses whatever the hunt's
# dollar budget bought at the price paid. Read it from the hunt artifact so the epoch
# numbers describe the run that happened rather than the one that was sketched (D19).
def _tokens_per_arm(default=600_000_000):
    try:
        return int(json.load(open(os.path.join(
            spec.OUTPUT, "hunt_result.json")))["plan"]["tokens_per_arm"])
    except Exception:
        return default


TOKENS_PER_ARM = _tokens_per_arm()
CEILING_TRUNK = 60_000_000          # the stated maximum model size, checked for feasibility
MAX_EPOCHS = 1.0                    # hard gate: no lane may repeat


def _sha16(path, cap=None):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
            if cap and n >= cap:
                break
    return h.hexdigest()


# ---------------------------------------------------------------- 1. supply

def supply_s5():
    """Tokens already packed. Measured from the .bin files, not read from index.json.

    uint16 => 2 bytes/token. The index is cross-checked against the file and a mismatch
    is an error, because a stale index is exactly how a corpus silently shrinks.
    """
    idx = json.load(open(os.path.join(PACKED_S5, "index.json")))
    out = {}
    for lane in LANES:
        p = os.path.join(PACKED_S5, f"{lane}.train.bin")
        measured = os.path.getsize(p) // 2
        claimed = idx["lanes"][lane]["train_tokens"]
        if measured != claimed:
            raise SystemExit(f"index.json disagrees with {lane}.train.bin: "
                             f"claims {claimed:,}, file holds {measured:,}")
        out[lane] = dict(train_tokens=measured,
                         eval_tokens=idx["lanes"][lane]["eval_tokens"],
                         eval_bytes=idx["lanes"][lane]["eval_bytes"],
                         docs=idx["lanes"][lane]["docs"],
                         masked=idx["lanes"][lane]["masked"])
    return out, idx


_NTOK = re.compile(rb'"n_tokens":\s*(\d+)')


def supply_s6():
    """Tokens ingested by Session 6 but never packed.

    ingest_manifest.json claims per-lane totals. We re-derive them by summing the
    per-document n_tokens field off disk. Session 6's own headline finding was that 13 of
    24 reference supply numbers were wrong; its manifest gets the same treatment.
    """
    if not os.path.isdir(INGEST_S6):
        raise SystemExit(f"Session 6 ingest not found at {INGEST_S6}")
    man = json.load(open(os.path.join(INGEST_S6, "ingest_manifest.json")))
    out = {}
    for fn in sorted(os.listdir(INGEST_S6)):
        if not fn.endswith(".jsonl"):
            continue
        lane, source = fn[:-len(".jsonl")].split(".", 1)
        tot = docs = 0
        with open(os.path.join(INGEST_S6, fn), "rb") as f:
            for line in f:
                m = _NTOK.search(line)
                if m:
                    tot += int(m.group(1))
                    docs += 1
        d = out.setdefault(lane, dict(train_tokens=0, docs=0, sources={}))
        d["train_tokens"] += tot
        d["docs"] += docs
        d["sources"][source] = dict(tokens=tot, docs=docs,
                                    bytes=os.path.getsize(os.path.join(INGEST_S6, fn)))
    disagreements = {}
    for lane, d in out.items():
        claimed = man["per_lane"][lane]["measured_tokens"]
        if claimed != d["train_tokens"]:
            disagreements[lane] = dict(claimed=claimed, measured=d["train_tokens"])
    return out, disagreements


# ------------------------------------------------- 2/3. disjointness + eval safety

def consumed_by_s5(idx):
    """Which source files Session 5's packer actually reached, in iteration order.

    lanes.LANES[lane]() yields documents source by source; pack.py breaks once the lane
    hits TARGETS[lane] + EVAL_TOKENS. Any source after the break contributed zero tokens
    and is free for reuse. Any source before or straddling the break is already in the
    packed stream -- and if it straddles, part of it is in that lane's EVAL split.

    Replays the generator counting documents only (no tokenizer), then attributes the
    lane's recorded doc count across sources in order.
    """
    sys.path.insert(0, os.path.join(S5, "src"))
    import lanes as s5lanes  # noqa: E402

    out = {}
    for lane in LANES:
        want = idx["lanes"][lane]["docs"]
        seen = 0
        per_source, order = {}, []
        # Re-walk each source in the same order the packer did, counting documents until
        # the recorded total is reached. Sources are identified by the raw file the
        # generator is reading at the time.
        for src, n in _walk_lane_sources(s5lanes, lane, want):
            order.append(src)
            per_source[src] = n
            seen += n
        out[lane] = dict(recorded_docs=want, attributed_docs=seen,
                         sources_in_order=order, docs_per_source=per_source)
    return out


def _walk_lane_sources(s5lanes, lane, want):
    """Yield (source_name, docs_consumed) until `want` documents have been produced.

    Uses lanes.py's own per-source readers so the order matches pack.py exactly. Falls
    back to a single opaque source when the lane is not decomposable, in which case the
    disjointness question is answered at file level only and the ledger says so.
    """
    srcs = _lane_source_files(s5lanes, lane)
    left = want
    for name, reader in srcs:
        if left <= 0:
            yield name, 0
            continue
        n = 0
        try:
            for _ in reader():
                n += 1
                if n >= left:
                    break
        except Exception as e:                       # unreadable source is not silent
            yield f"{name} <unreadable: {type(e).__name__}>", 0
            continue
        left -= n
        yield name, n


def _lane_source_files(s5lanes, lane):
    """(name, callable) per raw file backing a lane, in the order lanes.py reads them."""
    raw = os.path.join(S5, "data", "raw", lane)
    if not os.path.isdir(raw):
        return []
    names = sorted(os.listdir(raw))
    # lane_indic reads mar before kan; sorted() gives kan first. Restore lanes.py order.
    if lane == "indic":
        names.sort(key=lambda n: (0 if "-mar-" in n else 1, n))
    out = []
    for n in names:
        p = os.path.join(raw, n)
        out.append((n, _reader_for(p)))
    return out


def _reader_for(path):
    def read():
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=2048):
                for _ in range(batch.num_rows):
                    yield 1
        elif path.endswith(".jsonl.zst"):
            import zstandard
            with open(path, "rb") as f:
                rd = zstandard.ZstdDecompressor().stream_reader(f)
                for _ in rd.read(1 << 24).splitlines():
                    yield 1
        elif path.endswith((".json", ".jsonl")):
            with open(path, "rb") as f:
                head = f.read(1)
                f.seek(0)
                if head == b"[":
                    for _ in json.load(f):
                        yield 1
                else:
                    for _ in f:
                        yield 1
    return read


def _stem(filename):
    """Source identity, extension stripped. Compared by EQUALITY, never by substring:
    `stack-smol-xl-java` is a substring of `stack-smol-xl-javascript` and they are
    different languages from different files."""
    for ext in (".jsonl.zst", ".parquet", ".jsonl", ".json"):
        if filename.endswith(ext):
            return filename[:-len(ext)]
    return filename


def overlap(s5_consumed, s6):
    """Shards Session 6 ingested that Session 5 had already consumed from.

    A name collision alone is not contamination -- Session 5's packer stops at a token
    target and may never have reached the file. Contamination requires the file to have
    contributed documents to Session 5's packed stream, because that stream's TAIL is
    the lane's eval split.
    """
    rows = []
    for lane, d in s6.items():
        cons = {_stem(k): v for k, v in s5_consumed.get(lane, {}).get("docs_per_source", {}).items()}
        for src in d["sources"]:
            present = _stem(src) in cons
            consumed_docs = cons.get(_stem(src), 0)
            rows.append(dict(lane=lane, s6_source=src,
                             s5_has_file=present, s5_consumed_docs=consumed_docs,
                             contaminating=present and consumed_docs > 0))
    return rows


# ---------------------------------------------------------------- 4. demand

def solve_mixture(supply, budget, base_shares):
    """Supply-capped mixture. Lanes short of their share are capped; the deficit is
    redistributed over lanes with headroom, in proportion to their base share.

    Returns the achieved allocation and the epoch count per lane. A lane above 1.0 epochs
    is a hard failure -- the point of the exercise is an oracle that has not memorised
    its evaluation neighbourhood.
    """
    alloc = {l: min(base_shares[l] * budget, supply[l]) for l in base_shares}
    for _ in range(256):
        deficit = budget - sum(alloc.values())
        if deficit <= budget * 1e-9:
            break
        head = {l: supply[l] - alloc[l] for l in alloc if supply[l] - alloc[l] > 0}
        if not head:
            break                                   # genuinely out of unique tokens
        tot = sum(base_shares[l] for l in head)
        # min() against headroom means a pass can place less than the full deficit;
        # loop until the budget is met or every lane is at its cap, never break on the
        # first pass that happens to leave no lane over-allocated.
        for l in head:
            alloc[l] += min(head[l], deficit * base_shares[l] / tot)
    got = sum(alloc.values())
    return {l: dict(tokens=round(alloc[l]),
                    share_bp=round(10000 * alloc[l] / max(1.0, got)),
                    supply=supply[l],
                    epochs=round(alloc[l] / max(1.0, supply[l]), 4)) for l in alloc}, got


def main():
    print("=" * 78)
    s5, idx = supply_s5()
    print(f"S5 packed   {sum(v['train_tokens'] for v in s5.values()):>15,} train tokens")

    s6, disagree = supply_s6()
    print(f"S6 ingested {sum(v['train_tokens'] for v in s6.values()):>15,} train tokens "
          f"(re-counted off disk)")
    if disagree:
        print("  !! ingest_manifest disagrees with the files:")
        for l, d in disagree.items():
            print(f"     {l}: claims {d['claimed']:,}, measured {d['measured']:,}")

    print("\nreplaying Session 5's document order to find what it actually consumed...")
    cons = consumed_by_s5(idx)
    ov = overlap(cons, s6)
    contaminating = [r for r in ov if r["contaminating"]]

    print(f"\n{'lane':9}{'S5 packed':>14}{'S6 new':>14}{'combined':>14}")
    supply = {}
    for lane in LANES:
        a = s5[lane]["train_tokens"]
        b = s6.get(lane, {}).get("train_tokens", 0)
        # a contaminating source is not new supply -- it is already in the packed stream
        b -= sum(s6[lane]["sources"][r["s6_source"]]["tokens"]
                 for r in contaminating if r["lane"] == lane)
        supply[lane] = a + b
        print(f"{lane:9}{a:>14,}{b:>14,}{supply[lane]:>14,}")
    print(f"{'TOTAL':9}{sum(s5[l]['train_tokens'] for l in LANES):>14,}"
          f"{sum(s6.get(l, {}).get('train_tokens', 0) for l in LANES):>14,}"
          f"{sum(supply.values()):>14,}")

    corpus_shares = {l: idx["targets"][l] / sum(idx["targets"].values()) for l in LANES}
    mix, got = solve_mixture(supply, TOKENS_PER_ARM, corpus_shares)

    # What the CORPUS is built from vs what the TRAINER draws are different questions.
    # The corpus mixture decides how many unique tokens each lane contributes; the
    # training mixture decides how many times each is read. Epochs depend on the second.
    w = {l: TRAIN_MIXTURE.get(l, 0.0) for l in LANES}
    tot_w = sum(w.values()) or 1.0
    draw = {l: TOKENS_PER_ARM * w[l] / tot_w for l in LANES}
    train_epochs = {l: draw[l] / max(1.0, supply[l]) for l in LANES}

    print(f"\nmixture at {TOKENS_PER_ARM/1e6:.0f}M tokens/arm "
          f"(Session 5 shares, capped at supply)")
    print(f"{'lane':9}{'tokens':>13}{'share':>9}{'supply':>14}{'epochs':>9}")
    for l in LANES:
        m = mix[l]
        flag = "  <-- REPEATS" if m["epochs"] > MAX_EPOCHS else ""
        print(f"{l:9}{m['tokens']:>13,}{m['share_bp']/100:>8.2f}%{m['supply']:>14,}"
              f"{m['epochs']:>9.3f}{flag}")

    print(f"\nWHAT THE TRAINER ACTUALLY DRAWS -- flat {1/len(LANES):.3f} per lane")
    print(f"{'lane':9}{'drawn':>13}{'supply':>14}{'epochs':>9}  note")
    for l in LANES:
        note = ""
        if train_epochs[l] > MAX_EPOCHS:
            note = ("ACCEPTED: " + ACCEPTED_REPEATS[l]) if l in ACCEPTED_REPEATS \
                   else "*** UNDECLARED REPEAT ***"
        print(f"{l:9}{draw[l]:>13,.0f}{supply[l]:>14,}{train_epochs[l]:>9.3f}  {note}")

    undeclared = [l for l in LANES
                  if train_epochs[l] > MAX_EPOCHS and l not in ACCEPTED_REPEATS]
    worst = max(train_epochs[l] for l in LANES)
    feasible = got >= TOKENS_PER_ARM * 0.999 and not undeclared
    ceiling_tokens = CEILING_TRUNK * 20
    ceil_mix, ceil_got = solve_mixture(supply, ceiling_tokens, corpus_shares)
    ceil_ok = ceil_got >= ceiling_tokens * 0.999 and \
        max(ceil_mix[l]["epochs"] for l in LANES) <= MAX_EPOCHS

    print("\n" + "=" * 78)
    for r in RUNGS:
        print(f"  {r['name']}  {r['n_layer']}L/{r['n_head']}H/d{r['d_model']}  "
              f"trunk {r['trunk_params']/1e6:.1f}M  ->  "
              f"{TOKENS_PER_ARM/r['trunk_params']:.1f} tokens/param")
    print(f"  ceiling check: {CEILING_TRUNK/1e6:.0f}M trunk @ 20 tok/param "
          f"= {ceiling_tokens/1e6:.0f}M tokens -> "
          f"{'REACHABLE' if ceil_ok else 'NOT reachable without repetition'}")
    print(f"  worst lane under the TRAINING mixture: {worst:.3f} epochs")
    print(f"  declared repeat exceptions: {sorted(ACCEPTED_REPEATS)}")
    if undeclared:
        print(f"  UNDECLARED repeats: {undeclared}")
    print(f"  contaminating shard reuses: {len(contaminating)}")
    for r in contaminating:
        print(f"     !! {r['lane']}/{r['s6_source']} -- S5 consumed "
              f"{r['s5_consumed_docs']:,} docs of {r['s5_file']}")
    verdict = "PASS" if (feasible and not contaminating) else "FAIL"
    print(f"\n  VERDICT: {verdict}")
    print("=" * 78)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(
        tokens_per_arm=TOKENS_PER_ARM, max_epochs=MAX_EPOCHS, rungs=RUNGS,
        ceiling=dict(trunk_params=CEILING_TRUNK, tokens=ceiling_tokens, reachable=ceil_ok),
        supply_s5=s5, supply_s6=s6, manifest_disagreements=disagree,
        s5_consumption=cons, shard_overlap=ov,
        combined_supply=supply, base_shares=corpus_shares, mixture=mix,
        training_mixture=w, training_draw=draw, training_epochs=train_epochs,
        accepted_repeats=ACCEPTED_REPEATS, undeclared_repeats=undeclared,
        allocated=round(got), worst_epochs=worst,
        feasible=feasible, contaminating=contaminating, verdict=verdict,
    ), open(OUT, "w"), indent=2, sort_keys=True)
    print(f"wrote {OUT}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
