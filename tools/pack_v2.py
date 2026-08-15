"""Build the round-2 corpus: Session 5's packed stream extended with Session 6's ingest.

Reads its token budget from output/data_ledger.json and refuses to run if the ledger did
not return PASS. No token count is typed here (D19) -- change the plan by changing the
ledger, not by editing this file.

Three invariants, each of which has a way of failing silently:

  EVAL IS NOT REBUILT. Session 5's eval split is the tail of each lane's consumed stream,
  and its byte denominator is baked into index.json. Copying it verbatim is what keeps
  bits/byte comparable to round 1 and to Session 5. Re-splitting would move the
  denominator and every cross-session number with it.

  NEW DOCUMENTS APPEND AFTER THE TRAIN PREFIX, never interleave. Session 5's train.bin
  already excludes the eval tail; concatenating behind it cannot reintroduce an eval
  document, PROVIDED the appended source was never consumed by Session 5. That proviso is
  the ledger's disjointness check, and it is asserted again here rather than assumed.

  MASKED LANES MAY NOT GROW. Only `agentic` carries a per-token loss mask. Session 6
  ingested no agentic data, so the lane is copied whole. If that ever changes, the mask
  must be produced alongside the tokens or the lane silently trains on prompt text.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402

LEDGER = os.path.join(spec.SESSION_7, "assignment", "output", "data_ledger.json")
DEST = os.path.join(spec.SESSION_7, "assignment", "data_v2", "packed")
INGEST_S6 = os.path.join(spec.ERA_V5, "Session_6", "assignment", "corpus", "_ingested")
BATCH = 512
EOT = "<|endoftext|>"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def s6_files_for(lane, ledger):
    """Ingest files backing a lane, excluding anything the ledger flagged as already
    consumed by Session 5."""
    banned = {r["s6_source"] for r in ledger["contaminating"] if r["lane"] == lane}
    out = []
    for fn in sorted(os.listdir(INGEST_S6)):
        if not fn.endswith(".jsonl"):
            continue
        ln, source = fn[:-len(".jsonl")].split(".", 1)
        if ln != lane or source in banned:
            continue
        out.append((source, os.path.join(INGEST_S6, fn)))
    return out


def extend_lane(lane, target, tok, eot_id, ledger):
    """Return (train_ids, provenance) for one lane at exactly `target` tokens."""
    t0 = time.time()
    src = os.path.join(spec.PACKED, f"{lane}.train.bin")
    base = np.fromfile(src, dtype=np.uint16)
    prov = [dict(source="session5:" + lane + ".train.bin", tokens=int(len(base)), docs=None)]

    if len(base) >= target:
        # Truncating the Session 5 prefix would silently drop its provenance ordering.
        # It never happens under the current ledger; if the budget shrinks, say so.
        if len(base) > target:
            print(f"  {lane:9s} truncating Session 5 prefix {len(base):,} -> {target:,}")
        return base[:target], prov

    need = target - len(base)
    masked = os.path.exists(os.path.join(spec.PACKED, f"{lane}.train.mask"))
    if masked:
        raise SystemExit(f"{lane} is a masked lane and would grow by {need:,} tokens; "
                         f"loss masks for the new documents are not produced here")

    chunks, got, docs = [base], 0, 0
    for source, path in s6_files_for(lane, ledger):
        if got >= need:
            break
        n_src = tok_src = 0
        batch = []

        def flush():
            nonlocal got, docs, n_src, tok_src
            if not batch:
                return
            for enc in tok.encode_batch(batch):
                chunks.append(np.asarray(enc.ids, dtype=np.uint16))
                chunks.append(np.asarray([eot_id], dtype=np.uint16))
                got += len(enc.ids) + 1
                tok_src += len(enc.ids) + 1
                docs += 1
                n_src += 1
            batch.clear()

        with open(path, "rb") as f:
            for line in f:
                text = json.loads(line).get("text", "").replace("\x00", "")
                if not text.strip():
                    continue
                batch.append(text)
                if len(batch) >= BATCH:
                    flush()
                    if got >= need:
                        break
        flush()
        prov.append(dict(source="session6:" + source, tokens=int(tok_src), docs=int(n_src)))

    ids = np.concatenate(chunks)
    if len(ids) < target:
        raise SystemExit(f"{lane}: supply exhausted at {len(ids):,} of {target:,} tokens "
                         f"-- the ledger said this was feasible; re-run data_ledger.py")
    # The final batch overshoots `need` by up to BATCH documents; trim to the plan so the
    # written stream is exactly the token count the ledger allocated.
    ids = ids[:target]
    prov[0]["secs"] = round(time.time() - t0, 1)
    prov.append(dict(source="_appended_total", tokens=int(target - len(base)), docs=int(docs)))
    return ids, prov


def main():
    if not os.path.exists(LEDGER):
        raise SystemExit("run tools/data_ledger.py first")
    ledger = json.load(open(LEDGER))
    if ledger["verdict"] != "PASS":
        raise SystemExit(f"ledger verdict is {ledger['verdict']}; refusing to pack")

    tok = Tokenizer.from_file(spec.TOKENIZER)
    eot_id = tok.token_to_id(EOT)
    assert eot_id is not None
    old = json.load(open(spec.PACKED_INDEX))
    os.makedirs(DEST, exist_ok=True)

    print(f"budget {ledger['tokens_per_arm']:,} tokens/arm  vocab={tok.get_vocab_size()} "
          f"eot={eot_id}")
    lanes = {}
    for lane in [l for l in old["lanes"]]:
        target = ledger["mixture"][lane]["tokens"]
        ids, prov = extend_lane(lane, target, tok, eot_id, ledger)

        p = os.path.join(DEST, f"{lane}.train.bin")
        ids.tofile(p)
        assert os.path.getsize(p) // 2 == target, "written token count != plan"

        rec = dict(old["lanes"][lane])               # eval fields carry over unchanged
        rec.update(train_tokens=int(target),
                   epochs=ledger["mixture"][lane]["epochs"],
                   share_bp=ledger["mixture"][lane]["share_bp"],
                   provenance=prov,
                   sha256_train_bin=sha256_file(p))
        for suffix in ("eval.bin", "eval.mask", "train.mask"):
            s = os.path.join(spec.PACKED, f"{lane}.{suffix}")
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(DEST, f"{lane}.{suffix}"))
        lanes[lane] = rec
        print(f"  {lane:9s} {target/1e6:7.2f}M tok  "
              f"(+{(target - old['lanes'][lane]['train_tokens'])/1e6:6.2f}M new)  "
              f"{ledger['mixture'][lane]['epochs']:.3f} epochs")

    idx = dict(old)
    idx.update(lanes=lanes, targets={l: lanes[l]["train_tokens"] for l in lanes},
               built_from_ledger=sha256_file(LEDGER),
               total_train_tokens=sum(lanes[l]["train_tokens"] for l in lanes),
               note=old["note"] + " Round 2: train streams extended with Session 6 "
                                  "ingest; eval splits copied verbatim from Session 5 so "
                                  "the byte denominator is unchanged.")
    json.dump(idx, open(os.path.join(DEST, "index.json"), "w"), indent=2, sort_keys=True)
    tot = idx["total_train_tokens"]
    print(f"\ntotal {tot:,} train tokens -> {DEST}")
    print(f"  {tot*2/2**30:.2f} GiB to stage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
