"""The current policy network and helpers to load it.

Kept separate from the trainer so the viewer, recorder and bridge can load a
checkpoint without importing training code. The architecture is a placeholder
until the training design is settled; `load_policy` is the single place that
needs to know how a checkpoint maps to a network.
"""
import torch
import torch.nn as nn

from . import ACTION_DIMS, K_PROJ, K_SHAPES, K_TANKS, OBS_SELF, PROJ_F, SHAPE_F, TANK_F


# Nearest tanks, projectiles and shapes whose raw features also go straight into the trunk, in
# distance order. Pooling alone hides which entity is closest, and a supervised test showed the
# network learns "aim at the nearest shape" about ten times faster with them (docs/training-log.md).
ORDERED = (2, 4, 4)


# Network sizes by name. "small" is the original 267k-parameter network; "large" has about
# 4x the parameters, for when the small one plateaus (docs/training-log.md).
SIZES = {
    "small": dict(hidden=256, ent=64, self_dim=128, layers=2),
    "large": dict(hidden=512, ent=128, self_dim=256, layers=3),
    "xl": dict(hidden=1024, ent=192, self_dim=384, layers=3),
}


def _n_ordered(ordered):
    return ordered[0] * TANK_F + ordered[1] * PROJ_F + ordered[2] * SHAPE_F


# The self block's "kills this life / 10" input. It has no upper limit, so in a life of hours it goes
# far outside what training (lives of minutes) ever showed the network; see `kill_cap` below.
KILLS_IN = 38


class Policy(nn.Module):
    def __init__(self, hidden=256, ent=64, ordered=ORDERED, self_dim=128, layers=2):
        super().__init__()
        self.ordered = tuple(ordered)
        self.config = dict(hidden=hidden, ent=ent, ordered=self.ordered, self_dim=self_dim, layers=layers)
        n_ord = _n_ordered(self.ordered)
        self.self_enc = nn.Sequential(nn.Linear(OBS_SELF, self_dim), nn.ReLU(), nn.Linear(self_dim, self_dim), nn.ReLU())
        self.tank_enc = nn.Sequential(nn.Linear(TANK_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.proj_enc = nn.Sequential(nn.Linear(PROJ_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.shape_enc = nn.Sequential(nn.Linear(SHAPE_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        trunk = [nn.Linear(self_dim + 6 * ent + n_ord, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            trunk += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        # the kills input is cut off at this value (part of the checkpoint; infinity = off)
        self.register_buffer("kill_cap", torch.tensor(float("inf")))
        self.heads = nn.ModuleList([nn.Linear(hidden, d) for d in ACTION_DIMS])
        self.value = nn.Linear(hidden, 1)
        for h in self.heads:
            nn.init.orthogonal_(h.weight, 0.01)
            nn.init.zeros_(h.bias)
        nn.init.orthogonal_(self.value.weight, 1.0)

    @staticmethod
    def pool(x, mask):
        # x is the output of a ReLU, so it is >= 0: the max over the valid slots is the max of the
        # masked tensor (and 0 when no slot is valid). One temporary instead of four.
        xm = x * mask.unsqueeze(-1)
        return torch.cat([xm.amax(1), xm.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)], -1)

    def split(self, obs):
        o = 0
        s = obs[:, :OBS_SELF]; o += OBS_SELF
        t = obs[:, o:o + K_TANKS * TANK_F].view(-1, K_TANKS, TANK_F); o += K_TANKS * TANK_F
        p = obs[:, o:o + K_PROJ * PROJ_F].view(-1, K_PROJ, PROJ_F); o += K_PROJ * PROJ_F
        h = obs[:, o:o + K_SHAPES * SHAPE_F].view(-1, K_SHAPES, SHAPE_F)
        return s, t, p, h

    def forward(self, obs):
        s, t, p, h = self.split(obs)
        s = torch.cat([s[:, :KILLS_IN], torch.minimum(s[:, KILLS_IN:KILLS_IN + 1], self.kill_cap), s[:, KILLS_IN + 1:]], 1)
        z = torch.cat([self.self_enc(s),
                       self.pool(self.tank_enc(t), t[..., -1]),
                       self.pool(self.proj_enc(p), p[..., -1]),
                       self.pool(self.shape_enc(h), h[..., -1]),
                       t[:, :self.ordered[0]].flatten(1), p[:, :self.ordered[1]].flatten(1),
                       h[:, :self.ordered[2]].flatten(1)], -1)
        z = self.trunk(z)
        return [hd(z) for hd in self.heads], self.value(z).squeeze(-1)


def masked_logits(logits, masks):
    out = list(logits)
    ns = ACTION_DIMS[5]
    out[5] = logits[5].masked_fill(masks[:, :ns] == 0, -1e9)
    out[6] = logits[6].masked_fill(masks[:, ns:ns + ACTION_DIMS[6]] == 0, -1e9)
    return out


def act(policy, obs, masks, actions=None):
    logits, value = policy(obs)
    logits, value = [l.float() for l in logits], value.float()   # full precision from here on (mixed-precision runs)
    logits = masked_logits(logits, masks)
    lps = [torch.log_softmax(l, -1) for l in logits]
    if actions is None:   # Gumbel-max: argmax(log p + Gumbel noise) is a sample from p
        actions = torch.stack([(lp - torch.log(-torch.log(torch.rand_like(lp).clamp_min(1e-20)))).argmax(-1)
                               for lp in lps], 1)
    logp = sum(lp.gather(1, actions[:, i:i + 1]).squeeze(1) for i, lp in enumerate(lps))
    ent = sum(-(lp.exp() * lp).sum(-1) for lp in lps)
    return actions, logp, ent, value


def config_of(sd):
    """The Policy() arguments that produce a network matching this state dict."""
    self_dim = sd["self_enc.0.weight"].shape[0]
    ent = sd["tank_enc.0.weight"].shape[0]
    hidden = sd["trunk.0.weight"].shape[0]
    layers = sum(1 for k in sd if k.startswith("trunk.") and k.endswith(".weight"))
    n_ord = sd["trunk.0.weight"].shape[1] - self_dim - 6 * ent
    if n_ord == _n_ordered(ORDERED):
        ordered = ORDERED
    elif n_ord == 0:                             # checkpoint from before the ordered nearest entities
        ordered = (0, 0, 0)
    else:
        raise ValueError(f"cannot tell which nearest entities a checkpoint with {n_ord} ordered inputs uses")
    return dict(hidden=hidden, ent=ent, ordered=ordered, self_dim=self_dim, layers=layers)


def pad_aim_head(sd, bias=-1e9):
    """Checkpoints from before the aim-at-target actions have a 32-way aim head. Adds the new outputs at
    `bias`; the default makes them impossible, so an old policy plays exactly as before."""
    w, b = sd["heads.1.weight"], sd["heads.1.bias"]
    n = ACTION_DIMS[1] - w.shape[0]
    if n <= 0:
        return sd
    return {**sd, "heads.1.weight": torch.cat([w, w.new_zeros(n, w.shape[1])]),
            "heads.1.bias": torch.cat([b, b.new_full((n,), bias)])}


def policy_from_state_dict(sd, device="cpu"):
    """A network of the right size for this state dict, with its weights loaded."""
    policy = Policy(**config_of(sd)).to(device)
    sd = pad_aim_head(sd)
    policy.load_state_dict({"kill_cap": torch.tensor(float("inf")), **sd})   # absent in older checkpoints
    return policy


def load_policy(path, device="cpu"):
    """Load a checkpoint written by the trainer and return the network in eval mode."""
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    policy = policy_from_state_dict(sd, device)
    policy.eval()
    return policy
