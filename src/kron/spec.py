"""The specification as data. Nothing downstream hand-types a number.

Session 5's D19: the README is generated from this file plus output/*.json. A number that
cannot be generated does not appear. This is the structural fix for a research agent
having once invented a plausible table that nearly shipped.
"""
import os
from dataclasses import dataclass, field

# ---------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
ASSIGNMENT = os.path.abspath(os.path.join(HERE, "..", ".."))
SESSION_7 = os.path.abspath(os.path.join(ASSIGNMENT, ".."))
# Walking up two levels assumes the ERA_V5/Session_7/assignment layout. A deployment that
# flattens that -- a tarball unpacked somewhere else -- resolves ERA_V5 to the filesystem
# root and every Session 5 import fails with a bare ModuleNotFoundError, which is a
# miserable thing to debug on a box that is billing by the hour. The override makes the
# assumption explicit and checkable.
ERA_V5 = os.environ.get("ERA_V5_ROOT") or os.path.abspath(
    os.path.join(SESSION_7, ".."))

S5 = os.path.join(ERA_V5, "Session_5", "assignment")
S5_SRC = os.path.join(S5, "src")
S6_SRC = os.path.join(ERA_V5, "Session_6", "assignment", "src")

if not os.path.isdir(S5_SRC):
    raise RuntimeError(
        f"Session 5 sources not found at {S5_SRC}.\n"
        f"  ERA_V5 resolved to {ERA_V5!r} (from {'ERA_V5_ROOT' if os.environ.get('ERA_V5_ROOT') else 'path walk'}).\n"
        f"  Set ERA_V5_ROOT to the directory containing Session_5/ and Session_7/.")

TOKENIZER = os.path.join(S5, "data", "tokenizer", "tokenizer.json")
PACKED = os.path.join(S5, "data", "packed")
PACKED_INDEX = os.path.join(PACKED, "index.json")

# Round 2 trains on the extended corpus (Session 5's stream + Session 6's ingest, built by
# tools/pack_v2.py against output/data_ledger.json). Prefer it when present rather than
# requiring an env var: the dangerous mistake is silently training round 2 on round 1's
# 348M tokens, and a forgotten flag is exactly how that happens. Every run records the
# resolved path and the index hash so the choice is visible in the artifact, not implied.
PACKED_V2 = os.path.join(ASSIGNMENT, "data_v2", "packed")
CORPUS = os.environ.get("KRON_CORPUS") or (
    PACKED_V2 if os.path.isdir(PACKED_V2) else PACKED)
CORPUS_INDEX = os.path.join(CORPUS, "index.json")

OUTPUT = os.path.join(ASSIGNMENT, "output")

# ---------------------------------------------------------------- codec
CHAR_DIM = 256          # one row per byte value; fixed by UTF-8, not a choice
POS_DIM = 32            # the shipped byte window -- the parameter under examination
MAX_TRUE_LEN = 128      # length-head class count; covers the longest real token
NONE_CLASS = CHAR_DIM   # class 256 == "this byte position is past the end of the token"
BYTE_CLASSES = CHAR_DIM + 1

POS_DIM_SWEEP = [4, 8, 12, 16, 24, 32, 48, 64, 96]

# ---------------------------------------------------------------- reference scales
# V5's stated reference shape, used for the parameter arithmetic (never trained here).
V5_VOCAB = 131_072
V5_D_MODEL = 8_096
BYTES_PER_PARAM_ADAMW = 16   # 2 bf16 weight + 2 bf16 grad + 4 fp32 master + 4 + 4 moments

SCALE_TABLE_VOCABS = [32_768, 131_072, 1_000_000]


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    input_path: str      # "bpe" | "kronecker"
    output_head: str     # "vsoftmax" | "grid" | "grid_ar" | "grid_latent"
    isolates: str
    tied: bool = False
    capacity_matched: bool = False
    # AR byte-decoder width. E ships at 64, which is ~200K parameters -- 68x smaller than
    # the vocabulary matrix it replaces. Round 2 showed the AR structure buys 76 of the
    # 104-point gap D leaves; nobody has asked whether 200K is ENOUGH of it. Sweeping this
    # is the one lever with a strong prior that has never been tested.
    head_width: int = 64


ARMS = [
    Arm("A",  "BPE in, V-softmax out",        "bpe",       "vsoftmax",
        "control -- Session 5's model, unmodified"),
    Arm("B",  "Kronecker in, V-softmax out",  "kronecker", "vsoftmax",
        "the input codec alone"),
    Arm("C",  "BPE in, byte-grid out",        "bpe",       "grid",
        "the output head alone"),
    Arm("D",  "Kronecker in, byte-grid out",  "kronecker", "grid",
        "the naive V2 -- independent per-position classification"),
    Arm("Dp", "D, capacity-matched to E",     "kronecker", "grid",
        "de-confounds 'E won because it has more parameters'", capacity_matched=True),
    Arm("E",  "Kronecker in, AR byte decoder", "kronecker", "grid_ar",
        "the proposed fix -- byte p conditioned on bytes < p"),
    Arm("F",  "Kronecker in, latent + KL",    "kronecker", "grid_latent",
        "the instructor's own suggested direction, tested honestly"),
    Arm("Dt", "D with tied byte basis",       "kronecker", "grid",
        "one matrix serving both directions", tied=True),
]
# Decoder-capacity sweep. Identical to E in every other respect, so the only variable is
# how much capacity the byte decoder has. Compared against r1_E (width 64) already on disk.
ARMS += [Arm(f"E{w}", f"E with a {w}-wide AR byte decoder", "kronecker", "grid_ar",
             "is E's decoder capacity-limited?", head_width=w)
         for w in (96, 128, 192, 256)]

ARMS_BY_KEY = {a.key: a for a in ARMS}

# Arms that go to the GPU, one per card. Round 2 swaps F for Dt: F (latent/KL) produced
# 100% hallucination at both round-1 scales and is confounded with undertraining, so it
# cannot be resolved by a cheaper run; Dt is the minimum-parameter configuration and C4's
# 243x has only ever been computed, never trained. Dp is dropped because at d_model=416
# E's head is 17x SMALLER than D's, so "E won on parameters" is not a live confound.
GPU_ARMS = ["A", "D", "E", "Dt"]

# ---------------------------------------------------------------- training
@dataclass(frozen=True)
class RunSpec:
    tokens: int
    batch_size: int
    seq_len: int
    base_lr: float
    seeds: tuple = (1234,)

LOCAL_MAIN = RunSpec(tokens=40_000_000, batch_size=16, seq_len=512, base_lr=3e-3)
LOCAL_NOISE = RunSpec(tokens=20_000_000, batch_size=16, seq_len=512, base_lr=3e-3,
                      seeds=(1234, 5678, 9012))
NOISE_ARMS = ["A", "D", "E"]

# Measured, not the headline: 25 real Session 5 runs, 301.9M tokens, 141.1 min.
MEASURED_TOK_S_M4MAX = 35_662

# ---------------------------------------------------------------- diagnostics
AMBIGUITY_DECILES = 10
MIN_BUCKET_TOKENS = 2_000     # below this, merge deciles rather than trust the rate
ORACLE_TOPK_SWEEP = [3, 5, 10]

# ---------------------------------------------------------------- GPU
AWS_PROFILE = "windows-user-iseng"
AWS_REGION = "us-east-1"
GPU_INSTANCE = "g5.12xlarge"      # 4x A10G 24GB, 48 vCPU
GPU_AZ = "us-east-1a"             # cheapest spot at pre-flight
GPU_MAX_HOURS = 2
SELF_TERMINATE_MINUTES = 150      # hard backstop in user-data


# A10G datasheet figures, used only to turn measured tok/s into MFU and a bandwidth
# fraction. Both are peak/dense numbers -- the point of quoting them is to show how far
# from peak this workload runs, so an optimistic denominator is the honest one.
A10G_PEAK_TFLOPS_BF16 = 125.0
A10G_PEAK_TFLOPS_TF32 = 62.5
A10G_PEAK_TFLOPS_FP32 = 31.5
A10G_PEAK_BW_GBS = 600.0

# MFU must be quoted against the peak of the precision ACTUALLY USED. train_kron has no
# autocast, and PyTorch leaves matmul.allow_tf32 off by default, so these runs are plain
# fp32 -- peak 31.5 TFLOP/s, not 125. Dividing measured throughput by the bf16 peak
# understates efficiency by ~4x and reads as "the GPU is idle" when it is about half
# saturated. Round 1's README carries exactly that error (its "6.0-13.2% MFU" is
# 24-53% against fp32). Sixth denominator slip in this course; see D14, D17, D25, D33.
TRAINING_PRECISION = "fp32"
A10G_PEAK_TFLOPS = {"fp32": A10G_PEAK_TFLOPS_FP32, "tf32": A10G_PEAK_TFLOPS_TF32,
                    "bf16": A10G_PEAK_TFLOPS_BF16}


@dataclass(frozen=True)
class ModelSpec:
    n_layer: int
    n_head: int
    d_model: int
    seq_len: int
    vocab_size: int = 32_768
    # Non-vocabulary parameters: the only tensor budget identical across arms, and the
    # denominator every tokens/param figure in this session is quoted against. Declared
    # here and asserted against a built model in tests -- a silent drift would make the
    # plan's and the README's headline ratio wrong with nothing failing.
    trunk_params: int = 0

LOCAL_MODEL = ModelSpec(n_layer=4, n_head=4, d_model=256, seq_len=512,
                        trunk_params=11_602_176)
# Round 2's second rung. seq_len stays 512 so the ONLY difference from LOCAL_MODEL is
# parameter count -- round 1 moved scale and token budget together and could attribute
# its result to neither. Trunk (non-vocabulary) parameters: 11.6M -> 30.0M.
R2_MODEL = ModelSpec(n_layer=8, n_head=8, d_model=416, seq_len=512,
                     trunk_params=30_038_944)
# Deliberately matched to the ~121M scale at which the instructor reports being stuck.
GPU_MODEL = ModelSpec(n_layer=12, n_head=12, d_model=768, seq_len=1024,
                      trunk_params=110_119_680)

SCALES = {"local": LOCAL_MODEL, "mid": R2_MODEL, "gpu": GPU_MODEL}
