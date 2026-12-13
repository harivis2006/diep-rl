"""The current policy network and helpers to load it.

Kept separate from the trainer so the viewer, recorder and bridge can load a
checkpoint without importing training code. The architecture is a placeholder
until the training design is settled; `load_policy` is the single place that
needs to know how a checkpoint maps to a network.
"""
import torch
import torch.nn as nn

from . import ACTION_DIMS, K_PROJ, K_SHAPES, K_TANKS, OBS_SELF, PROJ_F, SHAPE_F, TANK_F


class Policy(nn.Module):
    def __init__(self, hidden=256, ent=64):
        super().__init__()
        self.self_enc = nn.Sequential(nn.Linear(OBS_SELF, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.tank_enc = nn.Sequential(nn.Linear(TANK_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.proj_enc = nn.Sequential(nn.Linear(PROJ_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.shape_enc = nn.Sequential(nn.Linear(SHAPE_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(128 + 6 * ent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(hidden, d) for d in ACTION_DIMS])
        self.value = nn.Linear(hidden, 1)
        for h in self.heads:
            nn.init.orthogonal_(h.weight, 0.01)
            nn.init.zeros_(h.bias)
        nn.init.orthogonal_(self.value.weight, 1.0)

    @staticmethod
    def pool(x, mask):
        m = mask.unsqueeze(-1)
        mx = (x * m - (1 - m) * 1e4).amax(1)
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return torch.cat([mx, mean], -1)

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
                       self.pool(self.shape_enc(h), h[..., -1])], -1)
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
    dists = [torch.distributions.Categorical(logits=l) for l in logits]
    if actions is None:
        actions = torch.stack([d.sample() for d in dists], 1)
    logp = torch.stack([d.log_prob(actions[:, i]) for i, d in enumerate(dists)], 1).sum(1)
    ent = torch.stack([d.entropy() for d in dists], 1).sum(1)
    return actions, logp, ent, value


def load_policy(path, device="cpu"):
    """Load a checkpoint written by the trainer and return the network in eval mode."""
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    policy = Policy().to(device)
    policy.load_state_dict(sd)
    policy.eval()
    return policy
