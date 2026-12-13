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


class Policy(nn.Module):
    def __init__(self, hidden=256, ent=64, ordered=ORDERED):
        super().__init__()
        self.ordered = tuple(ordered)
        n_ord = self.ordered[0] * TANK_F + self.ordered[1] * PROJ_F + self.ordered[2] * SHAPE_F
        self.self_enc = nn.Sequential(nn.Linear(OBS_SELF, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.tank_enc = nn.Sequential(nn.Linear(TANK_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.proj_enc = nn.Sequential(nn.Linear(PROJ_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.shape_enc = nn.Sequential(nn.Linear(SHAPE_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(128 + 6 * ent + n_ord, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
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


def load_policy(path, device="cpu"):
    """Load a checkpoint written by the trainer and return the network in eval mode."""
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    n_in = sd["trunk.0.weight"].shape[1]
    policy = Policy().to(device)
    if n_in != policy.trunk[0].in_features:      # checkpoint from before the ordered nearest entities
        policy = Policy(ordered=(0, 0, 0)).to(device)
    policy.load_state_dict(sd)
    policy.eval()
    return policy
