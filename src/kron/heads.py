"""Output heads. This is where the vocabulary either survives or dies.

H0  VSoftmaxHead   d_model x V          -- the control. The only head whose size depends
                                          on the vocabulary at all.
H1  ByteGridHead   d_model x (P x 257)  -- pos_dim independent 256-way classifications
                                          plus a NONE class carrying the token boundary.
                                          Predicted to mode-mix.
H2  ARByteHead     ~134K                -- byte p conditioned on bytes < p. The fix.
H3  LatentHead     encoder + decoder    -- the instructor's "predict a point cloud".

Comparability, which is the subtle part. These heads have DIFFERENT OUTPUT SPACES, so
nats-per-token is not even defined between a 32,768-way softmax and a 32x256 grid. The
only common currency is bits per byte, and to get there every head must report
-log p(next token) in nats:

  H0:  CE(logits, token_id)                       -- one term
  H1:  sum_p CE(logits[p], byte_p)                -- SUM, not mean, over real positions
                                                     only, so sum_p CE_p = -log p(bytes)
  H2:  same sum, but each factor is conditional   -- still -log p(bytes), chain rule
  H3:  Gaussian nats from the reconstruction      -- flagged as not-a-cross-entropy

Averaging instead of summing in H1/H2 would make the number depend on pos_dim rather than
on the data, which is the same class of denominator error that has bitten this course four
times already.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import spec


def byte_targets(input_ids, byte_buffer, length_buffer, none_class=spec.NONE_CLASS):
    """ids -> (targets (N, P) in [0, 256], lengths (N,)). Class 256 == past the end."""
    flat = input_ids.reshape(-1)
    b = byte_buffer.index_select(0, flat).long()
    L = length_buffer.index_select(0, flat).long()
    P = b.shape[1]
    pos = torch.arange(P, device=b.device).unsqueeze(0)
    return torch.where(pos < L.unsqueeze(1), b, torch.full_like(b, none_class)), L


def scored_positions(lengths, pos_dim, device):
    """Which byte slots enter -log p(token): the L real bytes AND the stop after them.

    A token is a variable-length byte string, so its probability is

        p(token) = prod_{p<L} p(byte_p | ...) * p(STOP at position L)

    Drop the stop term and the distribution is not normalised -- nothing stops the model
    putting mass on longer strings, and the resulting "bits/byte" is not a likelihood.
    Include the slots BEYOND the stop and bits/byte becomes a function of pos_dim rather
    than of the data, which is the denominator error this course has now hit five times.

    Exactly one stop slot, and none when the token filled the whole window.
    """
    pos = torch.arange(pos_dim, device=device).unsqueeze(0)
    return pos <= lengths.unsqueeze(1).clamp_max(pos_dim - 1)


class LengthHead(nn.Module):
    """Predicts the UNCLAMPED byte length. Only used to disambiguate truncation
    collisions at decode; never part of the primary loss."""

    def __init__(self, d_model, max_true_len=spec.MAX_TRUE_LEN):
        super().__init__()
        self.fc = nn.Linear(d_model, max_true_len, bias=False)
        nn.init.normal_(self.fc.weight, std=0.02)

    def forward(self, h):
        return self.fc(h)


class VSoftmaxHead(nn.Module):
    """H0. The control. Parameters scale with V and nothing else here does."""
    kind = "vsoftmax"

    def __init__(self, d_model, vocab_size, tied_weight=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.fc = nn.Linear(d_model, vocab_size, bias=False)
        if tied_weight is not None:
            self.fc.weight = tied_weight
        else:
            nn.init.normal_(self.fc.weight, std=0.02)

    def nats(self, h, target_ids, target_bytes=None, target_lengths=None):
        logits = self.fc(h)
        return F.cross_entropy(logits, target_ids, reduction="none"), {}

    @torch.no_grad()
    def decode_ids(self, h):
        return self.fc(h).argmax(dim=-1)

    @torch.no_grad()
    def logits_for_oracle(self, h):
        return self.fc(h)


class ByteGridHead(nn.Module):
    """H1 / D-tied. pos_dim independent classifications over 257 classes.

    `tied_projection` is the KroneckerEmbedding's own `nn.Linear(D, d_model)`. Its weight
    is (d_model, D); this head wants (D, d_model). They are exact transposes, so one
    matrix can serve both directions -- the "tied byte basis". The NONE class cannot live
    in that shared matrix (it has char_dim rows, not char_dim+1), so it gets its own tiny
    (d_model, pos_dim) stop head.

    This is a different proposition from tying a dense embedding to a dense head. That
    argument -- input wants meaning, output wants discrimination -- is about VOCABULARY
    rows. In the byte basis both directions are the same job: map between byte-grid space
    and model space.
    """
    kind = "grid"

    def __init__(self, d_model, pos_dim=spec.POS_DIM, char_dim=spec.CHAR_DIM,
                 tied_projection=None, hidden=None):
        super().__init__()
        self.pos_dim, self.char_dim = pos_dim, char_dim
        self.tied = tied_projection is not None
        self.mlp = None
        if hidden:                       # capacity-matching for the D' arm
            self.mlp = nn.Sequential(nn.Linear(d_model, hidden, bias=False), nn.GELU(),
                                     nn.Linear(hidden, d_model, bias=False))
            for m in self.mlp:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
        if self.tied:
            self.proj = tied_projection
            self.stop = nn.Linear(d_model, pos_dim, bias=False)
            nn.init.normal_(self.stop.weight, std=0.02)
        else:
            self.fc = nn.Linear(d_model, pos_dim * (char_dim + 1), bias=False)
            nn.init.normal_(self.fc.weight, std=0.02)

    def logits(self, h):
        if self.mlp is not None:
            h = h + self.mlp(h)
        if self.tied:
            # (N, D) in codec layout: index = byte*pos_dim + pos
            flat = F.linear(h, self.proj.weight.t())
            byte_logits = flat.view(*h.shape[:-1], self.char_dim, self.pos_dim)
            byte_logits = byte_logits.transpose(-2, -1)          # (N, P, char_dim)
            stop = self.stop(h).unsqueeze(-1)                    # (N, P, 1)
            return torch.cat([byte_logits, stop], dim=-1)        # (N, P, char_dim+1)
        return self.fc(h).view(*h.shape[:-1], self.pos_dim, self.char_dim + 1)

    def nats(self, h, target_ids, target_bytes, target_lengths):
        lg = self.logits(h)
        ce = F.cross_entropy(lg.reshape(-1, self.char_dim + 1),
                             target_bytes.reshape(-1), reduction="none")
        ce = ce.view(*target_bytes.shape)                        # (N, P)
        real = scored_positions(target_lengths, self.pos_dim, h.device)
        return (ce * real).sum(dim=1), {"per_pos_ce": ce, "real": real, "logits": lg}

    @torch.no_grad()
    def decode_bytes(self, h):
        """Free-running: every position committed independently. This is where a chimera
        can form -- nothing couples position p to position p-1."""
        lg = self.logits(h)
        pred = lg.argmax(dim=-1)                                  # (N, P)
        none = pred == spec.NONE_CLASS
        any_none = none.any(dim=1)
        L = torch.where(any_none, none.float().argmax(dim=1),
                        torch.full_like(pred[:, 0], self.pos_dim))
        pos = torch.arange(self.pos_dim, device=h.device).unsqueeze(0)
        return torch.where(pos < L.unsqueeze(1), pred, torch.zeros_like(pred)), L


class ARByteHead(nn.Module):
    """H2. One causal layer over the 32 byte slots, conditioned on the trunk state.

    Deliberately tiny: d_small=64 fixed, sequence length fixed at pos_dim. The only piece
    that scales with d_model is the FiLM conditioner, so this stays ~134K parameters at
    the toy scale and barely grows at target scale. It must not become a second
    transformer -- if it did, "we deleted the head" would be a lie.

    Teacher-forced and fully parallel at train time (the causal mask does the work).
    Genuinely serial only at decode.
    """
    kind = "grid_ar"
    BOS = spec.CHAR_DIM + 1                                       # 257

    def __init__(self, d_model, pos_dim=spec.POS_DIM, char_dim=spec.CHAR_DIM, d_small=64):
        super().__init__()
        self.pos_dim, self.char_dim, self.d_small = pos_dim, char_dim, d_small
        self.byte_emb = nn.Embedding(char_dim + 2, d_small)        # +NONE +BOS
        self.pos_emb = nn.Embedding(pos_dim, d_small)
        self.film = nn.Linear(d_model, 2 * d_small, bias=False)
        self.qkv = nn.Linear(d_small, 3 * d_small, bias=False)
        self.o = nn.Linear(d_small, d_small, bias=False)
        self.norm = nn.LayerNorm(d_small)
        self.mlp = nn.Sequential(nn.Linear(d_small, 2 * d_small), nn.GELU(),
                                 nn.Linear(2 * d_small, d_small))
        self.out = nn.Linear(d_small, char_dim + 1, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _body(self, prev_bytes, h):
        N, P = prev_bytes.shape
        pos = torch.arange(P, device=h.device).unsqueeze(0).expand(N, -1)
        x = self.byte_emb(prev_bytes) + self.pos_emb(pos)
        gamma, beta = self.film(h).chunk(2, dim=-1)
        x = x * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        y = self.norm(x)
        q, k, v = self.qkv(y).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1),
                                           v.unsqueeze(1), is_causal=True).squeeze(1)
        x = x + self.o(a)
        x = x + self.mlp(self.norm(x))
        return self.out(x)                                        # (N, P, char_dim+1)

    def _shift(self, target_bytes):
        bos = torch.full_like(target_bytes[:, :1], self.BOS)
        return torch.cat([bos, target_bytes[:, :-1]], dim=1)

    def nats(self, h, target_ids, target_bytes, target_lengths):
        lg = self._body(self._shift(target_bytes), h)
        ce = F.cross_entropy(lg.reshape(-1, self.char_dim + 1),
                             target_bytes.reshape(-1), reduction="none")
        ce = ce.view(*target_bytes.shape)
        real = scored_positions(target_lengths, self.pos_dim, h.device)
        return (ce * real).sum(dim=1), {"per_pos_ce": ce, "real": real, "logits": lg}

    @torch.no_grad()
    def decode_bytes(self, h):
        """Genuinely autoregressive: each byte sees what was actually committed before it.
        That coupling is the whole mechanism by which a chimera becomes unlikely."""
        N = h.shape[0]
        prev = torch.full((N, self.pos_dim), self.BOS, dtype=torch.long, device=h.device)
        out = torch.zeros((N, self.pos_dim), dtype=torch.long, device=h.device)
        for p in range(self.pos_dim):
            lg = self._body(prev, h)[:, p]
            nxt = lg.argmax(dim=-1)
            out[:, p] = nxt
            if p + 1 < self.pos_dim:
                prev[:, p + 1] = nxt
        none = out == spec.NONE_CLASS
        any_none = none.any(dim=1)
        L = torch.where(any_none, none.float().argmax(dim=1),
                        torch.full_like(out[:, 0], self.pos_dim))
        pos = torch.arange(self.pos_dim, device=h.device).unsqueeze(0)
        return torch.where(pos < L.unsqueeze(1), out, torch.zeros_like(out)), L


class LatentHead(nn.Module):
    """H3. The instructor's own direction: predict a distribution, not a point.

    Bottlenecked deliberately. The literal reading (d_latent = D = 8192) benchmarks
    SLOWER than the V-softmax control it is meant to replace at V=32,768, because the
    encoder's d x 2D matmul costs about what a d x V softmax costs. One expansion in the
    decoder instead of two in the encoder recovers that.

    Honest prior: a single diagonal Gaussian can signal THAT the model is uncertain, but
    cannot commit to WHICH of two discrete modes. argmax of a mean that sits between "cat"
    and "dog" is still a chimera. We expect this to help the optimisation landscape rather
    than fix mode mixing, and we report that either way.
    """
    kind = "grid_latent"

    def __init__(self, d_model, D, d_latent=256, hidden=512, beta=0.01):
        super().__init__()
        self.D, self.d_latent, self.beta = D, d_latent, beta
        # Calibrated on held-out residuals before eval. Left at 1.0 the constant term
        # 0.5*D*log(2*pi*sigma^2) swamps everything and the "bits/byte" is meaningless.
        self.register_buffer("sigma", torch.ones(()), persistent=False)
        self.enc = nn.Linear(d_model, 2 * d_latent, bias=False)
        self.dec = nn.Sequential(nn.Linear(d_latent, hidden), nn.GELU(),
                                 nn.Linear(hidden, D))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_latent(self, h):
        mu, logvar = self.enc(h).chunk(2, dim=-1)
        return mu, logvar.clamp(-8, 8)

    def nats(self, h, target_ids, target_bytes, target_lengths, code_target=None,
             sigma=None):
        mu, logvar = self.forward_latent(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        rec = self.dec(z)
        mse = F.mse_loss(rec, code_target, reduction="none").sum(dim=-1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)
        # Gaussian nats, so the number is at least on the same axis as the others.
        # Flagged everywhere it is reported: this is NOT a cross-entropy, and it is not
        # honestly comparable to a discrete head's bits/byte. F's real metric is its
        # decode behaviour, not this.
        s = float(sigma if sigma is not None else self.sigma)
        gauss_nats = 0.5 * mse / (s ** 2) + 0.5 * self.D * math.log(2 * math.pi * s ** 2)
        return gauss_nats, {"mse": mse, "kl": kl,
                            "train_loss": mse + self.beta * kl, "rec": rec}

    @torch.no_grad()
    def calibrate_sigma(self, h, code_target):
        """RMS residual on held-out data. Without this the Gaussian nats are dominated by
        a constant that has nothing to do with the model."""
        mu, _ = self.forward_latent(h)
        rec = self.dec(mu)
        self.sigma.fill_(max(float((rec - code_target).pow(2).mean().sqrt()), 1e-4))
        return float(self.sigma)

    @torch.no_grad()
    def decode_bytes(self, h, pos_dim=spec.POS_DIM, char_dim=spec.CHAR_DIM):
        from .codec import decode_codec
        mu, _ = self.forward_latent(h)
        return decode_codec(self.dec(mu), char_dim=char_dim, pos_dim=pos_dim)


def head_param_count(kind, d_model, vocab_size, pos_dim=spec.POS_DIM,
                     char_dim=spec.CHAR_DIM, d_small=64, d_latent=256, hidden=512,
                     tied=False):
    """Analytic, never measured -- C4 is arithmetic and is not gated on a float."""
    P, C = pos_dim, char_dim
    if kind == "vsoftmax":
        return d_model * vocab_size
    if kind == "grid":
        return (d_model * P if tied else d_model * P * (C + 1))
    if kind == "grid_ar":
        return ((C + 2) * d_small + P * d_small + d_model * 2 * d_small
                + 3 * d_small * d_small + d_small * d_small
                + 2 * (d_small * 2 * d_small) + d_small * (C + 1))
    if kind == "grid_latent":
        D = C * P
        return d_model * 2 * d_latent + d_latent * hidden + hidden * D
    raise ValueError(kind)
