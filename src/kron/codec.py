"""The Kronecker byte codec, and its inverse.

Forward (this is the published technique, arXiv:2605.29459):
a token's UTF-8 bytes mark cells in a char_dim x pos_dim grid at (byte value, byte
position). Flattened index is `byte_value * pos_dim + pos`, so the flat vector is a
row-major (char_dim, pos_dim) array. Each marked cell carries 1/sqrt(L), then the whole
vector is z-normalised. Nothing here is learned.

Inverse (this is the part Session 7's assignment asks for). The central observation of
this whole assignment is that THE CODEC IS ALREADY INVERTIBLE and always was:

  - in the raw code, column p < L holds exactly one nonzero entry among char_dim rows,
    because a byte position has exactly one byte value;
  - z-normalisation is (x - mean)/std with a scalar mean and a POSITIVE scalar std, i.e.
    a strictly increasing affine map, so it cannot reorder anything;
  - therefore argmax over the byte-value axis recovers the byte at every real position,
    and columns p >= L are constant, which is how you recover L.

So `decode_codec(encode(t)) == t` exactly, for every token whose first pos_dim bytes are
unique in the vocabulary. There is no inversion bug to fix. What is ill-posed is
*regressing* a code vector: a regression target has no reason to land on the discrete
manifold of valid codes. The fix is to classify the grid, not to regress it -- see heads.py.

dtype note: mean/std are computed in fp32 and cast back explicitly. Session 6 was bitten
by `apply_rope` returning fp32 under bf16, which `scaled_dot_product_attention` rejects as
mixed dtype -- invisible on CPU, fatal on GPU. This is the same shape of bug.
"""
import torch


def codec_output_dim(char_dim: int = 256, pos_dim: int = 32) -> int:
    return char_dim * pos_dim


def kronecker_codec(byte_sequences, lengths, char_dim=256, pos_dim=32,
                    length_normalize=True, z_normalize=True, eps=1e-6,
                    out_dtype=None):
    """(B, pos_dim) uint8 bytes + (B,) lengths -> (B, char_dim*pos_dim) float code.

    `lengths` must already be clamped to pos_dim (that is L = min(len(bytes), pos_dim),
    the value the reference module stores in its `_length_buffer`). Bytes at positions
    >= L are ignored regardless of what the buffer holds there.
    """
    device = byte_sequences.device
    B = byte_sequences.shape[0]
    D = codec_output_dim(char_dim, pos_dim)

    bytes_long = byte_sequences.to(torch.long)
    lens_long = lengths.to(torch.long).to(device)

    pos = torch.arange(pos_dim, device=device).unsqueeze(0).expand(B, -1)
    lin_idx = bytes_long * pos_dim + pos          # row-major (char_dim, pos_dim)
    valid = pos < lens_long.unsqueeze(1)

    if length_normalize:
        scales = torch.rsqrt(lens_long.clamp_min(1).to(torch.float32))
        src = valid.to(torch.float32) * scales.unsqueeze(1)
    else:
        src = valid.to(torch.float32)

    out = torch.zeros((B, D), device=device, dtype=torch.float32)
    out.scatter_add_(dim=1, index=lin_idx, src=src)

    if z_normalize:
        mean = out.mean(dim=-1, keepdim=True)
        std = (out - mean).std(dim=-1, keepdim=True) + eps
        out = (out - mean) / std

    return out if out_dtype is None else out.to(out_dtype)


def decode_codec(code, char_dim=256, pos_dim=32):
    """(B, char_dim*pos_dim) code -> ((B, pos_dim) bytes, (B,) lengths).

    The inverse of `kronecker_codec`, exact up to truncation collisions. Works on a
    z-normalised code because z-normalisation cannot reorder a column.

    Length recovery: a real column has one entry strictly above the rest; an empty column
    is flat. We separate them on the column's max-minus-median gap, which is scale-free
    under z-normalisation. Empty columns are only ever a SUFFIX (positions >= L), so we
    take L as the first empty column rather than counting non-empty ones -- that way a
    freak flat column in the middle cannot silently shorten the token.
    """
    B = code.shape[0]
    grid = code.view(B, char_dim, pos_dim)            # (B, char_dim, pos_dim)
    vals, idx = grid.max(dim=1)                       # (B, pos_dim) each
    med = grid.median(dim=1).values
    occupied = (vals - med) > 1e-3

    # first unoccupied column = L; all-occupied means L == pos_dim
    not_occ = ~occupied
    any_empty = not_occ.any(dim=1)
    first_empty = torch.where(
        any_empty,
        not_occ.float().argmax(dim=1),
        torch.full((B,), pos_dim, device=code.device, dtype=torch.long),
    )
    lengths = first_empty.to(torch.long)

    pos = torch.arange(pos_dim, device=code.device).unsqueeze(0).expand(B, -1)
    byte_seq = torch.where(pos < lengths.unsqueeze(1), idx, torch.zeros_like(idx))
    return byte_seq.to(torch.uint8), lengths
