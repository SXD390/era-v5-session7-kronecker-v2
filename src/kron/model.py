"""The model: Session 5's trunk, with the two token-facing ends swappable.

The trunk is imported, not copied. Attention, RoPE, SwiGLU, RMSNorm and the depth-scaled
init all come from Session_5/assignment/src/model.py unchanged, so any difference between
arms is attributable to the input codec or the output head and to nothing else. Arm A is
literally that file's Transformer with a byte-blind head.

That swappability is the architectural point the lesson makes: the module's whole visible
behaviour is [B,T] ints in, [B,T,D] floats out, so a compression decision this aggressive
can be made, measured and reversed without touching attention or the dataloader.
"""
import os
import sys

import torch
import torch.nn as nn

from . import spec

sys.path.insert(0, spec.S5_SRC)
from model import Block, Config, RMSNorm, rope_tables  # noqa: E402

from .embedding import KroneckerEmbedding                # noqa: E402
from .heads import (ARByteHead, ByteGridHead, LatentHead, LengthHead,  # noqa: E402
                    VSoftmaxHead, byte_targets)


class KronTransformer(nn.Module):
    def __init__(self, cfg: Config, arm, byte_buffer, length_buffer, true_length,
                 pos_dim=spec.POS_DIM, char_dim=spec.CHAR_DIM, dp_hidden=384):
        super().__init__()
        self.cfg, self.arm = cfg, arm
        self.pos_dim, self.char_dim = pos_dim, char_dim
        self.register_buffer("_bb", byte_buffer, persistent=False)
        self.register_buffer("_lb", length_buffer, persistent=False)
        self.register_buffer("_tl", true_length, persistent=False)

        if arm.input_path == "kronecker":
            self.embed = KroneckerEmbedding(cfg.vocab_size, cfg.d_model,
                                            byte_buffer, length_buffer,
                                            char_dim=char_dim, pos_dim=pos_dim)
            self.in_proj = self.embed.projection
        else:
            self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.embed.weight, std=0.02)
            self.in_proj = None

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model)

        k = arm.output_head
        if k == "vsoftmax":
            self.head = VSoftmaxHead(cfg.d_model, cfg.vocab_size)
        elif k == "grid":
            self.head = ByteGridHead(
                cfg.d_model, pos_dim=pos_dim, char_dim=char_dim,
                tied_projection=self.in_proj if arm.tied else None,
                hidden=dp_hidden if arm.capacity_matched else None)
        elif k == "grid_ar":
            self.head = ARByteHead(cfg.d_model, pos_dim=pos_dim, char_dim=char_dim,
                                   d_small=getattr(arm, "head_width", 64))
        elif k == "grid_latent":
            self.head = LatentHead(cfg.d_model, char_dim * pos_dim)
        else:
            raise ValueError(k)

        self.length_head = (LengthHead(cfg.d_model) if k != "vsoftmax" else None)
        self._cos = self._sin = None

        for n, p in self.named_parameters():          # GPT-2 depth-scaled residual init
            if n.endswith(("o.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    # ------------------------------------------------------------------ trunk
    def _rope(self, T, device, dtype):
        if self._cos is None or self._cos.shape[0] < T or self._cos.device != device:
            c, s = rope_tables(max(T, self.cfg.seq_len), self.cfg.d_head,
                               self.cfg.rope_theta, device, dtype)
            self._cos, self._sin = c, s
        return self._cos, self._sin

    def hidden(self, idx):
        x = self.embed(idx)
        cos, sin = self._rope(idx.shape[1], idx.device, x.dtype)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.norm(x)

    # ------------------------------------------------------------------ loss
    def targets_for(self, target_ids):
        tb, tl = byte_targets(target_ids, self._bb, self._lb, none_class=spec.NONE_CLASS)
        return tb, tl

    def nats(self, idx, target_ids, want_extras=False):
        """-log p(next token) in nats, per position. The one comparable currency."""
        h = self.hidden(idx).reshape(-1, self.cfg.d_model)
        y = target_ids.reshape(-1)
        if self.head.kind == "vsoftmax":
            n, extra = self.head.nats(h, y)
            return n, (extra if want_extras else {})
        tb, tl = self.targets_for(target_ids)
        if self.head.kind == "grid_latent":
            code = self.embed.code_for(target_ids).reshape(-1, self.head.D) \
                if isinstance(self.embed, KroneckerEmbedding) else None
            n, extra = self.head.nats(h, y, tb, tl, code_target=code)
        else:
            n, extra = self.head.nats(h, y, tb, tl)
        if want_extras:
            extra.update(target_bytes=tb, target_lengths=tl, hidden=h)
        return n, (extra if want_extras else {})

    def train_loss(self, idx, target_ids, loss_mask=None):
        n, extra = self.nats(idx, target_ids, want_extras=True)
        if self.head.kind == "grid_latent":
            n = extra["train_loss"]
        if self.length_head is not None:
            tl_true = self._tl.index_select(0, target_ids.reshape(-1)).long()
            lg = self.length_head(extra["hidden"])
            n = n + 0.1 * nn.functional.cross_entropy(lg, tl_true, reduction="none")
        if loss_mask is None:
            return n.mean()
        m = loss_mask.reshape(-1)
        return (n * m).sum() / m.sum().clamp_min(1)

    def num_params(self, token_facing=False):
        tf = set()
        if self.in_proj is not None:
            tf.add(id(self.in_proj.weight))
        elif isinstance(self.embed, nn.Embedding):
            tf.add(id(self.embed.weight))
        for p in self.head.parameters():
            tf.add(id(p))
        tot = sum(p.numel() for p in self.parameters())
        face = sum(p.numel() for p in self.parameters() if id(p) in tf)
        return face if token_facing else tot


def build(arm, model_spec, byte_buffer, length_buffer, true_length, device,
          pos_dim=spec.POS_DIM):
    cfg = Config(vocab_size=model_spec.vocab_size, n_layer=model_spec.n_layer,
                 n_head=model_spec.n_head, d_model=model_spec.d_model,
                 seq_len=model_spec.seq_len, tie_embeddings=False)
    m = KronTransformer(cfg, arm, byte_buffer, length_buffer, true_length,
                        pos_dim=pos_dim)
    return m.to(device), cfg
