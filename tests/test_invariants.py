"""Invariants. Each one is a way a result could look right and be wrong.

Run: .venv/bin/python -m pytest tests/ -q
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from kron import model as M
from kron import spec
from kron.codec import decode_codec, kronecker_codec
from kron.embedding import build_byte_tables, collision_report, token_strings
from kron.heads import (ARByteHead, ByteGridHead, byte_targets, head_param_count,
                        scored_positions)


@pytest.fixture(scope="module")
def tables():
    return build_byte_tables(spec.TOKENIZER, spec.LOCAL_MODEL.vocab_size,
                             pos_dim=spec.POS_DIM)


# ------------------------------------------------------------------ codec
def test_c0_byte_recovery_is_exact(tables):
    """The premise of the whole assignment: the codec is already invertible."""
    bb, lb, _ = tables
    for i in range(0, 32768, 8192):
        b, l = bb[i:i + 8192], lb[i:i + 8192]
        gb, gl = decode_codec(kronecker_codec(b, l, pos_dim=spec.POS_DIM),
                              pos_dim=spec.POS_DIM)
        pos = torch.arange(spec.POS_DIM).unsqueeze(0)
        real = pos < l.long().unsqueeze(1)
        assert torch.equal(gl, l.long())
        assert bool(((gb.long() == b.long()) | ~real).all())


def test_znorm_cannot_reorder_a_column():
    """Decoding by argmax is only valid because z-normalisation is a strictly increasing
    affine map. If that ever stopped being true, decode would silently start lying."""
    b = torch.randint(0, 256, (64, spec.POS_DIM), dtype=torch.uint8)
    l = torch.randint(1, spec.POS_DIM + 1, (64,), dtype=torch.int16)
    raw = kronecker_codec(b, l, z_normalize=False, pos_dim=spec.POS_DIM)
    zed = kronecker_codec(b, l, z_normalize=True, pos_dim=spec.POS_DIM)
    g_raw = raw.view(64, 256, spec.POS_DIM).argmax(dim=1)
    g_zed = zed.view(64, 256, spec.POS_DIM).argmax(dim=1)
    assert torch.equal(g_raw, g_zed)


def test_codec_has_no_trainable_parameters(tables):
    from kron.embedding import KroneckerEmbedding
    bb, lb, _ = tables
    e = KroneckerEmbedding(spec.LOCAL_MODEL.vocab_size, 256, bb, lb)
    names = {n for n, _ in e.named_parameters()}
    assert names == {"projection.weight"}, names


def test_collisions_are_asserted_not_assumed(tables):
    """A tokenizer retrain would move this silently. Pin it."""
    r = collision_report(*tables)
    assert r["vocab_size"] == 32768
    assert r["n_tokens_colliding"] == 43
    assert r["degenerate_share_bp"] == 8140
    assert r["n_truncated"] == 42


def test_special_token_codes_are_unique(tables):
    """EOT and PAD must not share a code with any real token.

    A byte-level BPE alphabet has a fallback token for every byte value, including 0x00 --
    so encoding EOT as a single null collides with that fallback and the model cannot
    distinguish end-of-document from a null byte. This asserts the property against the
    real vocabulary instead of trusting the reasoning.
    """
    bb, lb, _ = tables
    keys = {}
    for tid in range(bb.shape[0]):
        L = int(lb[tid])
        keys.setdefault((bytes(bb[tid, :L].tolist()), L), []).append(tid)
    for special in (0, 1):
        L = int(lb[special])
        group = keys[(bytes(bb[special, :L].tolist()), L)]
        assert group == [special], f"special {special} collides with {group}"


# ------------------------------------------------------------------ heads
def test_scored_positions_includes_exactly_one_stop():
    """p(token) needs the stop symbol or it is not normalised over variable-length
    strings; it must not include the slots after the stop or bits/byte becomes a
    function of pos_dim rather than of the data."""
    L = torch.tensor([0, 1, 5, spec.POS_DIM - 1, spec.POS_DIM])
    m = scored_positions(L, spec.POS_DIM, torch.device("cpu"))
    counts = m.sum(dim=1).tolist()
    assert counts == [1, 2, 6, spec.POS_DIM, spec.POS_DIM]


def test_byte_targets_mark_the_boundary(tables):
    bb, lb, _ = tables
    ids = torch.tensor([[100, 200, 300]])
    t, L = byte_targets(ids, bb, lb)
    for i in range(3):
        assert int(t[i, int(L[i]):].min()) == spec.NONE_CLASS if int(L[i]) < spec.POS_DIM else True


def test_l0_of_a_byte_head_is_uniform_over_scored_slots():
    """A fresh head must sit at E[#scored]*ln(257). Anywhere else and it is broken in a
    way that still trains to a plausible number."""
    torch.manual_seed(0)
    d, N = 128, 512
    head = ByteGridHead(d, pos_dim=spec.POS_DIM)
    for m in head.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.zeros_(m.weight)
    h = torch.randn(N, d)
    L = torch.randint(1, 8, (N,))
    tb = torch.randint(0, 256, (N, spec.POS_DIM))
    nats, _ = head.nats(h, None, tb, L)
    expected = scored_positions(L, spec.POS_DIM, h.device).sum(1).float() \
        * math.log(spec.BYTE_CLASSES)
    assert torch.allclose(nats, expected, rtol=1e-4)


def test_tied_byte_basis_shares_one_matrix(tables):
    """The input projection and the byte head are exact transposes. If that ever stops
    being true the tying is silently a no-op."""
    from kron.embedding import KroneckerEmbedding
    bb, lb, _ = tables
    emb = KroneckerEmbedding(spec.LOCAL_MODEL.vocab_size, 256, bb, lb)
    head = ByteGridHead(256, tied_projection=emb.projection)
    assert head.proj.weight is emb.projection.weight
    assert emb.projection.weight.shape == (256, spec.CHAR_DIM * spec.POS_DIM)
    # What tying buys is MARGINAL parameters: the shared matrix is already paid for by
    # the input path, so the head adds only its stop logits. Counting the shared matrix
    # against the head would hide the entire saving.
    shared = id(emb.projection.weight)
    marginal = sum(p.numel() for p in head.parameters() if id(p) != shared)
    untied = sum(p.numel() for p in ByteGridHead(256).parameters())
    assert marginal == 256 * spec.POS_DIM
    assert marginal < untied / 100


def test_head_params_are_vocabulary_independent():
    """C4, the whole point. Only the control scales with V."""
    for V in (32_768, 131_072, 1_000_000):
        assert head_param_count("grid", 768, V) == head_param_count("grid", 768, 32_768)
        assert head_param_count("grid_ar", 768, V) == head_param_count("grid_ar", 768, 32_768)
    assert head_param_count("vsoftmax", 768, 1_000_000) > \
        30 * head_param_count("grid", 768, 1_000_000)


def test_ar_head_stays_small():
    """If the 'tiny' decoder grew into a second transformer, deleting the head would be a
    lie. Pin it against the trunk it hangs off."""
    n = head_param_count("grid_ar", spec.GPU_MODEL.d_model, 32_768)
    assert n < 300_000, n


def test_ar_decode_is_causal():
    """Byte p must not see byte p+1. If it could, teacher forcing would leak the answer
    and every AR result would be meaningless."""
    torch.manual_seed(0)
    head = ARByteHead(64, pos_dim=8, d_small=32).eval()
    h = torch.randn(4, 64)
    a = torch.randint(0, 256, (4, 8))
    b = a.clone()
    b[:, 5:] = (b[:, 5:] + 7) % 256
    with torch.no_grad():
        la = head._body(head._shift(a), h)
        lb = head._body(head._shift(b), h)
    assert torch.allclose(la[:, :5], lb[:, :5], atol=1e-5)
    assert not torch.allclose(la[:, 6:], lb[:, 6:], atol=1e-5)


# ------------------------------------------------------------------ discipline
def test_no_float_gates_in_reported_artifacts():
    """D23. Losses differ in the last bits across CPU/MPS/CUDA, so a float gate fails on
    the grader's machine for reasons unrelated to correctness. Gates are integers."""
    import json
    p = os.path.join(spec.OUTPUT, "preflight.json")
    if not os.path.exists(p):
        pytest.skip("run preflight first")
    r = json.load(open(p))
    assert isinstance(r["c0a_pass"], bool)
    assert isinstance(r["c0b_ceiling_bp"], int)
    for row in r["sweep"]:
        assert all(isinstance(row[k], int) for k in
                   ("rate_bp", "degenerate_share_bp", "exact_decoded"))


def test_positive_control_gate_passed():
    """The metric must be shown able to see mode mixing before any result using it counts."""
    import json
    p = os.path.join(spec.OUTPUT, "positive_control.json")
    if not os.path.exists(p):
        pytest.skip("run positive_control first")
    r = json.load(open(p))
    assert r["gate_pass"] is True
    assert r["h1_chimeras_in_ambiguous"] > r["h2_chimeras_in_ambiguous"]
    assert r["h1_chimeras_in_deterministic"] == 0


# ---------------------------------------------------------------- round 2 corpus

def _ledger():
    p = os.path.join(spec.OUTPUT, "data_ledger.json")
    if not os.path.exists(p):
        pytest.skip("data_ledger.json not built")
    return json.load(open(p))


def test_ledger_refuses_repetition():
    """No lane may exceed one epoch. Repeating documents inflates the control arm's
    confidence on text it has already seen, and that confidence IS the ambiguity axis."""
    led = _ledger()
    worst = max(v["epochs"] for v in led["mixture"].values())
    assert worst <= led["max_epochs"], f"worst lane at {worst} epochs"
    assert led["verdict"] == "PASS"


def test_ledger_found_no_contaminating_shard():
    """A Session 6 shard that Session 5 also consumed would re-import that lane's eval
    documents into train, because Session 5's eval split is the tail of its own stream."""
    assert _ledger()["contaminating"] == []


def test_v2_corpus_preserves_session5_prefix():
    """The extension appends; it must never rewrite what Session 5 packed. A changed
    prefix would silently move every cross-session bits/byte number."""
    if spec.CORPUS == spec.PACKED:
        pytest.skip("v2 corpus not built")
    idx = json.load(open(spec.CORPUS_INDEX))
    for lane in idx["lanes"]:
        ref = np.fromfile(os.path.join(spec.PACKED, f"{lane}.train.bin"),
                          dtype=np.uint16, count=4096)
        new = np.fromfile(os.path.join(spec.CORPUS, f"{lane}.train.bin"),
                          dtype=np.uint16, count=4096)
        assert np.array_equal(ref, new), f"{lane}: Session 5 prefix was rewritten"


def test_v2_corpus_is_self_consistent():
    """Every lane's .bin holds exactly the token count its own index claims.

    Deliberately NOT compared against the ledger's current per-lane allocation: the
    corpus was BUILT to a 600M plan, while the run DRAWS whatever the dollar budget
    bought (504.5M). Those are different quantities and asserting one against the other
    conflates corpus size with run length -- how many unique tokens exist versus how many
    get read. A truncated sync is what this catches, and gpu_gates gate 0 repeats it
    on-box before any training starts.
    """
    if spec.CORPUS == spec.PACKED:
        pytest.skip("v2 corpus not built")
    idx = json.load(open(spec.CORPUS_INDEX))
    for lane, rec in idx["lanes"].items():
        on_disk = os.path.getsize(os.path.join(spec.CORPUS, f"{lane}.train.bin")) // 2
        assert on_disk == rec["train_tokens"], \
            f"{lane}: {on_disk:,} on disk, index claims {rec['train_tokens']:,}"


def test_corpus_is_large_enough_for_the_run():
    """The corpus must hold at least what the run will draw, in total."""
    if spec.CORPUS == spec.PACKED:
        pytest.skip("v2 corpus not built")
    idx = json.load(open(spec.CORPUS_INDEX))
    have = sum(r["train_tokens"] for r in idx["lanes"].values())
    assert have >= _ledger()["tokens_per_arm"], f"corpus {have:,} < run draw"


def test_r2_rung_is_the_size_the_plan_claims():
    """Sizing is by TRUNK parameters. If R2_MODEL drifts, the tokens/param headline in
    the plan and the README silently becomes wrong."""
    bb, lb, tl = build_byte_tables(spec.TOKENIZER, spec.R2_MODEL.vocab_size, spec.POS_DIM)
    m, _ = M.build(spec.ARMS_BY_KEY["A"], spec.R2_MODEL, bb, lb, tl, torch.device("cpu"))
    voc = sum(p.numel() for n, p in m.named_parameters()
              if "tok_emb" in n or n.startswith("head."))
    trunk = sum(p.numel() for p in m.parameters()) - voc
    assert trunk == spec.R2_MODEL.trunk_params, f"R2 trunk is {trunk:,}"


def test_declared_trunk_params_match_built_models():
    """Every ModelSpec's declared trunk count is what a built arm A actually has."""
    for name, ms in (("LOCAL", spec.LOCAL_MODEL), ("R2", spec.R2_MODEL),
                     ("GPU", spec.GPU_MODEL)):
        bb, lb, tl = build_byte_tables(spec.TOKENIZER, ms.vocab_size, spec.POS_DIM)
        m, _ = M.build(spec.ARMS_BY_KEY["A"], ms, bb, lb, tl, torch.device("cpu"))
        voc = sum(p.numel() for n, p in m.named_parameters()
                  if "tok_emb" in n or n.startswith("head."))
        got = sum(p.numel() for p in m.parameters()) - voc
        assert got == ms.trunk_params, f"{name}: declared {ms.trunk_params:,}, built {got:,}"


def test_ledger_models_the_mixture_the_trainer_uses():
    """The ledger's epoch gate must be computed from train_kron's own FLAT mixture.

    The first version derived demand from Session 5's CORPUS shares while the trainer
    drew a flat 1/8 per lane. Every lane read <=1.0 epochs when math was really at 2.06.
    A gate that models a different mixture than the trainer is not a gate.
    """
    from kron.train_kron import FLAT
    led = _ledger()
    assert set(led["training_mixture"]) >= set(FLAT), "ledger lost lanes the trainer draws"
    for lane, w in FLAT.items():
        assert led["training_mixture"][lane] == w, f"{lane}: ledger {led['training_mixture'][lane]} vs trainer {w}"


def test_every_repeated_lane_is_declared():
    """A lane over one epoch is allowed only with a written reason. An undeclared repeat
    is indistinguishable from a gate that silently passed (D26)."""
    led = _ledger()
    over = [l for l, e in led["training_epochs"].items() if e > led["max_epochs"]]
    for lane in over:
        assert lane in led["accepted_repeats"], f"{lane} repeats {led['training_epochs'][lane]:.2f}x undeclared"
        assert len(led["accepted_repeats"][lane]) > 20, f"{lane}: reason too thin to be a reason"
    assert led["undeclared_repeats"] == []


def test_ledger_budget_matches_the_run_that_launched():
    """Epoch numbers must describe the run that happened, not the one that was planned."""
    import json as _j
    p = os.path.join(spec.OUTPUT, "hunt_result.json")
    if not os.path.exists(p):
        pytest.skip("no hunt result")
    assert _ledger()["tokens_per_arm"] == _j.load(open(p))["plan"]["tokens_per_arm"]
