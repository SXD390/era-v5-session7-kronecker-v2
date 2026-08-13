"""Byte tables for a vocabulary, and the Kronecker input path.

`build_byte_tables` is the bridge back across the seam Session 2 drew: the embedding
layer needs the token TEXT, not just its integer id. That is a deliberate trade in this
technique, not an accident.

Three tables come out, and keeping them distinct matters:
  byte_buffer   (V, pos_dim) uint8  -- first pos_dim bytes, what the codec sees
  length_buffer (V,)         int16  -- L = min(len, pos_dim), what the codec scales by
  true_length   (V,)         int16  -- unclamped byte length, which ONLY the length head
                                       and collision disambiguation may use
The codec genuinely discards everything past pos_dim. `true_length` is not a way to get
it back; it is how we measure what was lost.
"""
import json
import sys

import torch
import torch.nn as nn

from .codec import codec_output_dim, kronecker_codec

# Special tokens carry no meaningful UTF-8 identity, and their literal spelling
# ("<|endoftext|>") is ordinary ASCII that real text could collide with.
#
# pack.py:119 strips \x00 from every document, so byte 0 never occurs in corpus content.
# But a byte-level BPE alphabet contains a fallback token for EVERY byte value including
# 0x00, so a single-null encoding collides with that token and the model cannot tell
# end-of-document from a null byte. A DOUBLE null is safe: the fallback tokens are one
# byte each, and no merge over a byte the corpus never contains can ever be learned.
# test_special_token_codes_are_unique asserts this against the real vocabulary rather
# than trusting the argument.
SPECIAL_BYTES = {0: [0x00, 0x00], 1: [0x00, 0x01]}   # <|endoftext|>, <|pad|>


def _byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode: printable char -> raw byte."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_strings(tokenizer_path):
    """id -> raw bytes, for every id in the vocabulary."""
    with open(tokenizer_path) as f:
        spec = json.load(f)
    vocab = spec["model"]["vocab"]
    dec = _byte_decoder()
    out = {}
    for tok, tid in vocab.items():
        try:
            out[tid] = bytes(dec[ch] for ch in tok)
        except KeyError:                       # not byte-level (an added token)
            out[tid] = tok.encode("utf-8")
    for a in spec.get("added_tokens", []):
        out[a["id"]] = bytes(SPECIAL_BYTES.get(a["id"], list(a["content"].encode())))
    return out


def build_byte_tables(tokenizer_path, vocab_size, pos_dim=32, max_true_len=128):
    id2bytes = token_strings(tokenizer_path)
    byte_buffer = torch.zeros((vocab_size, pos_dim), dtype=torch.uint8)
    length_buffer = torch.zeros((vocab_size,), dtype=torch.int16)
    true_length = torch.zeros((vocab_size,), dtype=torch.int16)
    for tid in range(vocab_size):
        b = id2bytes.get(tid, b"")
        true_length[tid] = min(len(b), max_true_len - 1)
        L = min(len(b), pos_dim)
        length_buffer[tid] = L
        if L:
            byte_buffer[tid, :L] = torch.tensor(list(b[:L]), dtype=torch.uint8)
    return byte_buffer, length_buffer, true_length


def collision_report(byte_buffer, length_buffer, true_length):
    """Which tokens share a code, and how many of those are degenerate.

    Two tokens collide iff their first pos_dim bytes AND their clamped lengths agree --
    that is exactly when the codec produces an identical vector, so no amount of training
    can ever separate them. This is the hard ceiling on any inverse, which is why it is
    asserted on every run rather than measured once: a tokenizer retrain would move it
    silently.

    "Degenerate" = the colliding prefix is a single byte value repeated (runs of spaces,
    dashes, box-drawing). Those collisions are real but carry no semantic content, so the
    split matters far more than the headline rate.
    """
    groups = {}
    V = byte_buffer.shape[0]
    for tid in range(V):
        L = int(length_buffer[tid])
        key = (bytes(byte_buffer[tid, :L].tolist()), L)
        groups.setdefault(key, []).append(tid)

    colliding = {k: v for k, v in groups.items() if len(v) > 1}
    n_tokens = sum(len(v) for v in colliding.values())
    degenerate = {k: v for k, v in colliding.items() if len(set(k[0])) <= 1}
    n_degenerate = sum(len(v) for v in degenerate.values())
    over = int((true_length > length_buffer).sum())

    return dict(
        vocab_size=V,
        n_groups=len(colliding),
        n_tokens_colliding=n_tokens,
        n_tokens_degenerate=n_degenerate,
        rate_bp=round(10000 * n_tokens / V),
        degenerate_share_bp=round(10000 * n_degenerate / n_tokens) if n_tokens else 0,
        n_truncated=over,
        truncated_bp=round(10000 * over / V),
        max_true_len=int(true_length.max()),
    )


class KroneckerEmbedding(nn.Module):
    """[B, T] ids -> [B, T, d_model] floats. One trainable matrix, no vocabulary in it.

    `mode="dynamic"` recomputes the codec per batch from the byte buffer. `mode="cached"`
    materialises the whole (V, D) table once. Cached is faster but costs V*D*4 bytes --
    1.07 GB at V=32,768, and 32.8 GB at the 1M vocabulary that is the entire point of the
    technique. So dynamic is the production path and cached is a small-V convenience.
    """

    def __init__(self, vocab_size, d_model, byte_buffer, length_buffer,
                 char_dim=256, pos_dim=32, mode="dynamic"):
        super().__init__()
        self.vocab_size, self.d_model = vocab_size, d_model
        self.char_dim, self.pos_dim = char_dim, pos_dim
        self.D = codec_output_dim(char_dim, pos_dim)
        self.mode = mode
        self.register_buffer("_byte_buffer", byte_buffer.to(torch.uint8), persistent=False)
        self.register_buffer("_length_buffer", length_buffer.to(torch.int16), persistent=False)
        self.projection = nn.Linear(self.D, d_model, bias=False)
        nn.init.normal_(self.projection.weight, std=1.0 / (self.D ** 0.5))
        if mode == "cached":
            with torch.no_grad():
                self.register_buffer("_table", self._codec(
                    torch.arange(vocab_size)), persistent=False)

    def _codec(self, flat_ids):
        return kronecker_codec(
            self._byte_buffer.index_select(0, flat_ids),
            self._length_buffer.index_select(0, flat_ids),
            char_dim=self.char_dim, pos_dim=self.pos_dim)

    def code_for(self, input_ids):
        flat = input_ids.reshape(-1)
        code = (self._table.index_select(0, flat) if self.mode == "cached"
                else self._codec(flat))
        return code.view(*input_ids.shape, self.D)

    def forward(self, input_ids):
        code = self.code_for(input_ids)
        return self.projection(code.to(self.projection.weight.dtype))
