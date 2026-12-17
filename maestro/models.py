"""Actor and critic networks of MAESTRO."""
import torch
import torch.nn as nn


class VehicleActor(nn.Module):
    """Shared CAV actor: Gaussian policy over the raw acceleration."""

    def __init__(self, obs_dim=9, role_dim=8, hidden=128):
        super().__init__()
        self.role_emb = nn.Embedding(2, role_dim)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + role_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, 1)
        self.log_std = nn.Linear(hidden, 1)
        self.acc_min = -4.5
        self.acc_max = 2.6

        target_acc = 0.0
        tanh_target = (2 * target_acc - (self.acc_max + self.acc_min)) / (self.acc_max - self.acc_min)
        init_bias = torch.atanh(torch.tensor(tanh_target)).item()
        nn.init.constant_(self.mu.bias, init_bias)
        nn.init.constant_(self.mu.weight, 0.01)

    def forward(self, obs, role_idx):
        if torch.isnan(obs).any():
            obs = torch.where(torch.isnan(obs), torch.zeros_like(obs), obs)
        e = self.role_emb(role_idx)
        h = self.trunk(torch.cat([obs, e], dim=-1))
        mu_raw = self.mu(h).squeeze(-1)
        log_std = self.log_std(h).squeeze(-1).clamp(-2.0, 0.5)
        mu = self.acc_min + (self.acc_max - self.acc_min) * (torch.tanh(mu_raw) + 1) / 2
        if torch.isnan(mu).any():
            mu = torch.where(torch.isnan(mu), torch.zeros_like(mu), mu)
        std = log_std.exp()
        if torch.isnan(std).any():
            std = torch.where(torch.isnan(std), torch.ones_like(std) * 0.3, std)
        return mu, std


class SignalActor(nn.Module):
    """Shared traffic signal actor: categorical distribution over keep / switch / extend."""

    def __init__(self, obs_dim=8, hidden=128, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        if torch.isnan(x).any():
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
        logits = self.net(x)
        if torch.isnan(logits).any():
            logits = torch.where(torch.isnan(logits), torch.zeros_like(logits), logits)
        return logits


class EntityAttentionCritic(nn.Module):
    """Centralized value network: self-attention over the agent entities."""

    def __init__(self, ent_dim=16, hidden=128, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=ent_dim, num_heads=heads, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(ent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, entities):
        z, _ = self.attn(entities, entities, entities, need_weights=False)
        return self.fc(z.mean(dim=1)).squeeze(-1)


class RoleManager:
    """Hysteresis role of a CAV: near (1) or far (0) from its stop line."""

    def __init__(self, base_enter=80.0, base_exit_delta=20.0):
        self.base_enter = base_enter
        self.base_exit_delta = base_exit_delta
        self.role = {}

    def update(self, vid, dist_to_stop, lane_len):
        enter_m = min(self.base_enter, 0.8 * lane_len)
        exit_m = min(enter_m + self.base_exit_delta, lane_len)
        r = self.role.get(vid, "far")
        if r == "near" and dist_to_stop > exit_m:
            self.role[vid] = "far"
        elif r == "far" and dist_to_stop <= enter_m:
            self.role[vid] = "near"
        return self.role.get(vid, "far")
