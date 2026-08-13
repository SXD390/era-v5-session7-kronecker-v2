"""Pre-flight gates. Run before anything costs time or money.

Gate C0  -- the codec is invertible on the real vocabulary. If this fails, the premise of
            the whole assignment is wrong and nothing downstream is worth running.
Sweep    -- collision rate against pos_dim, split degenerate vs content, so the ceiling on
            any inverse is a measured number rather than an assumption.

Everything here is CPU-only and takes seconds. It writes output/preflight.json, which the
README is generated from.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kron import spec
from kron.codec import decode_codec, kronecker_codec
from kron.embedding import build_byte_tables, collision_report


def c0_invertibility(byte_buffer, length_buffer, pos_dim, chunk=4096):
    """Encode every token, decode it back, count exact BYTE recoveries.

    Two claims live here and conflating them is the easy mistake:

      C0a  code -> BYTES is exact. decode must return the same byte string and the same
           length. This is the claim the assignment is actually about, because a
           byte-structured output head emits bytes, not ids.
      C0b  code -> TOKEN ID is exact only up to truncation collisions. Two ids whose
           first pos_dim bytes agree share one code, so no decoder can tell them apart.
           That is the ceiling, and it is a property of the vocabulary, not of the decoder.

    C0a holding while C0b does not is not a contradiction: the bytes come back perfectly,
    you just cannot always say which vocabulary entry they came from -- and a model that
    predicts bytes never needs to.
    """
    V = byte_buffer.shape[0]
    exact = 0
    for i in range(0, V, chunk):
        bb = byte_buffer[i:i + chunk]
        lb = length_buffer[i:i + chunk]
        code = kronecker_codec(bb, lb, char_dim=spec.CHAR_DIM, pos_dim=pos_dim)
        got_b, got_l = decode_codec(code, char_dim=spec.CHAR_DIM, pos_dim=pos_dim)
        pos = torch.arange(pos_dim).unsqueeze(0)
        real = pos < lb.to(torch.long).unsqueeze(1)
        same_bytes = ((got_b.long() == bb.long()) | ~real).all(dim=1)
        same_len = got_l == lb.to(torch.long)
        exact += int((same_bytes & same_len).sum())
    return exact, V


def main():
    os.makedirs(spec.OUTPUT, exist_ok=True)
    report = {"tokenizer": os.path.relpath(spec.TOKENIZER, spec.ERA_V5),
              "char_dim": spec.CHAR_DIM, "sweep": []}

    for pos_dim in spec.POS_DIM_SWEEP:
        bb, lb, tl = build_byte_tables(spec.TOKENIZER, spec.LOCAL_MODEL.vocab_size,
                                       pos_dim=pos_dim, max_true_len=spec.MAX_TRUE_LEN)
        coll = collision_report(bb, lb, tl)
        exact, V = c0_invertibility(bb, lb, pos_dim)
        ceiling = V - coll["n_tokens_colliding"] + coll["n_groups"]
        row = dict(coll, pos_dim=pos_dim, exact_decoded=exact,
                   decodable_ceiling=ceiling)
        report["sweep"].append(row)
        print(f"pos_dim={pos_dim:3d}  exact={exact}/{V}  ceiling={ceiling}  "
              f"colliding={coll['n_tokens_colliding']} "
              f"({coll['rate_bp']}bp, {coll['degenerate_share_bp']}bp degenerate)  "
              f"truncated={coll['n_truncated']}")

    shipped = [r for r in report["sweep"] if r["pos_dim"] == spec.POS_DIM][0]
    report["shipped"] = shipped
    # C0a: byte recovery is exact for EVERY token, at every pos_dim in the sweep.
    report["c0a_pass"] = all(r["exact_decoded"] == r["vocab_size"] for r in report["sweep"])
    report["c0a_min_rate_bp"] = min(
        round(10000 * r["exact_decoded"] / r["vocab_size"]) for r in report["sweep"])
    # C0b: token-id recovery, capped by collisions. Reported, never gated on.
    report["c0b_ceiling_bp"] = round(
        10000 * shipped["decodable_ceiling"] / shipped["vocab_size"])

    path = os.path.join(spec.OUTPUT, "preflight.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"\nC0a byte recovery, all pos_dim: "
          f"{'PASS' if report['c0a_pass'] else 'FAIL'} "
          f"(worst {report['c0a_min_rate_bp']}bp of tokens exact)")
    print(f"C0b token-id ceiling at pos_dim={spec.POS_DIM}: "
          f"{shipped['decodable_ceiling']}/{shipped['vocab_size']} "
          f"= {report['c0b_ceiling_bp']}bp -- capped by "
          f"{shipped['n_tokens_colliding']} colliding tokens, "
          f"{shipped['degenerate_share_bp']}bp of which are degenerate repeats")
    print(f"wrote {path}")
    return 0 if report["c0a_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
