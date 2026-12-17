"""MAESTRO learner: CTDE-MAPPO with shared CAV and signal actors and an entity-attention critic."""
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal, Categorical

from .models import VehicleActor, SignalActor, EntityAttentionCritic, RoleManager
from .safety import safe_acceleration_bounds


def compute_gae(rewards, values, dones, gamma, lam):
    rewards = rewards.squeeze(-1) if rewards.dim() > 1 else rewards
    values = values.squeeze(-1) if values.dim() > 1 else values
    dones = dones.squeeze(-1) if dones.dim() > 1 else dones
    T = len(rewards)
    advantages = torch.zeros(T, device=rewards.device)
    lastgaelam = 0.0
    for t in reversed(range(T)):
        nextnonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nextnonterminal - values[t]
        lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
        advantages[t] = lastgaelam
    returns = advantages + values[:-1]
    return advantages, returns


@dataclass
class Config:
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    rollout_T: int = 128
    ppo_epochs: int = 10
    minibatch_steps: int = 64
    grad_clip: float = 0.5
    std_min: float = 0.001
    std_max: float = 0.3
    init_acc: float = 1.0


class Trainer:
    def __init__(self, env, cfg: Config, device='cpu'):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(device)
        self.role_manager = RoleManager()
        self.actor_v = VehicleActor().to(self.device)
        self.actor_s = SignalActor().to(self.device)
        self.critic = EntityAttentionCritic().to(self.device)

        # The output layer is initialized so that the untrained CAV policy requests init_acc m/s^2.
        lo, hi = self.actor_v.acc_min, self.actor_v.acc_max
        tgt = (2 * cfg.init_acc - (hi + lo)) / (hi - lo)
        torch.nn.init.constant_(self.actor_v.mu.bias, float(torch.atanh(torch.tensor(tgt))))

        self.opt_actor = torch.optim.Adam(
            [{'params': self.actor_v.parameters(), 'lr': cfg.actor_lr},
             {'params': self.actor_s.parameters(), 'lr': cfg.actor_lr}])
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.opt_steps = 0

    # ------------------------------------------------------------------ observations
    def _pack_veh_obs(self, obs):
        vids, obs_list, roles = [], [], []
        for vid, vinfo in obs['vehicles'].items():
            if vinfo['type'] != 'CAV':
                continue
            role = self.role_manager.update(vid, vinfo['dist_to_stop'], vinfo['lane_len'])
            tls_val = 1.0 if vinfo['tls_state'] in ['r', 'y'] else 0.0
            speed = max(0.0, min(vinfo.get('speed', 0.0), 30.0))
            dist_to_stop = max(0.0, min(vinfo.get('dist_to_stop', 0.0), 500.0))
            tls_dist = max(0.0, min(vinfo.get('tls_dist', 100.0), 500.0))
            gap = max(0.0, min(vinfo.get('gap', 100.0), 200.0))
            rel_speed = max(-20.0, min(vinfo.get('rel_speed', 0.0), 20.0))
            lane_len = max(1.0, min(vinfo.get('lane_len', 200.0), 500.0))
            tls_time_remaining = max(0.0, min(vinfo.get('tls_time_remaining', 15.0), 90.0))
            obs_list.append([
                speed / 13.89,
                dist_to_stop / 200.0,
                tls_dist / 200.0,
                gap / 100.0,
                rel_speed / 13.89,
                1.0 if role == 'near' else 0.0,
                tls_val,
                lane_len / 200.0,
                tls_time_remaining / 30.0,
            ])
            roles.append(1 if role == 'near' else 0)
            vids.append(vid)
        if not vids:
            return torch.empty((0, 9), device=self.device), torch.empty((0,), dtype=torch.long, device=self.device), []
        return (torch.tensor(obs_list, dtype=torch.float32, device=self.device),
                torch.tensor(roles, dtype=torch.long, device=self.device),
                vids)

    def _pack_sig_obs(self, obs):
        tids = list(obs['signals'].keys())
        if not tids:
            return torch.empty((0, 8), device=self.device), []
        rows = []
        for t in tids:
            d = obs['signals'][t]
            c = lambda v, hi: max(0.0, min(float(v), hi))
            rows.append([c(d.get('halt_A', 0), 25) / 25.0, c(d.get('halt_B', 0), 25) / 25.0,
                         c(d.get('moving_A', 0), 25) / 25.0, c(d.get('moving_B', 0), 25) / 25.0,
                         c(d.get('wait_A', 0), 300) / 300.0, c(d.get('wait_B', 0), 300) / 300.0,
                         c(d.get('green_left', 0), 84) / 42.0, c(d.get('phase', 0), 16) / 3.0])
        return torch.tensor(rows, dtype=torch.float32, device=self.device), tids

    def _build_entities(self, vobs, sobs, dim=16):
        v = vobs[:, :8] if vobs.shape[0] > 0 else torch.zeros((1, 8), device=self.device)
        s = F.pad(sobs, (0, max(0, 8 - sobs.shape[1]))) if sobs.shape[0] > 0 else torch.zeros((1, 8), device=self.device)
        ents = torch.cat([v, s], dim=0).unsqueeze(0)
        return F.pad(ents, (0, max(0, dim - ents.shape[-1])))

    # ------------------------------------------------------------------ acting
    def _act(self, obs, mode):
        """mode: 'train' | 'sampled' | 'deterministic'. Returns the rollout record."""
        vobs, roles, vids = self._pack_veh_obs(obs)
        sobs, tids = self._pack_sig_obs(obs)
        cfg = self.cfg
        rec = dict(vobs=vobs, roles=roles, vids=vids, sobs=sobs, tids=tids,
                   veh_actions={}, sig_actions={}, v=None, s=None)
        sample = mode in ('train', 'sampled')
        with torch.no_grad():
            if vobs.shape[0] > 0:
                mu, std = self.actor_v(vobs, roles)
                std = torch.clamp(std, cfg.std_min, cfg.std_max)
                dist = Normal(mu, std)
                a_raw = dist.sample() if sample else mu
                bounds = safe_acceleration_bounds(vobs)
                a_exec = torch.max(torch.min(a_raw, bounds[:, 1]), bounds[:, 0])
                rec['veh_actions'] = {vid: float(a) for vid, a in zip(vids, a_exec.tolist())}
                rec['v'] = (vobs.clone(), roles.clone(), a_raw.clone(),
                            dist.log_prob(a_raw).detach(), a_exec)
            if sobs.shape[0] > 0:
                dist_s = Categorical(logits=self.actor_s(sobs))
                a_s = dist_s.sample() if sample else dist_s.logits.argmax(dim=-1)
                rec['sig_actions'] = {tid: int(a) for tid, a in zip(tids, a_s.tolist())}
                rec['s'] = (sobs.clone(), a_s.clone(), dist_s.log_prob(a_s).detach())
        return rec

    # ------------------------------------------------------------------ update
    def _update(self, buf, last_obs, diag):
        cfg = self.cfg
        T = len(buf['rew'])
        rewards, dones = torch.cat(buf['rew']), torch.cat(buf['done'])
        with torch.no_grad():
            nv, _, _ = self._pack_veh_obs(last_obs)
            ns, _ = self._pack_sig_obs(last_obs)
            next_value = self.critic(self._build_entities(nv, ns))
            values = torch.stack(buf['val'] + [next_value])
        adv, ret = compute_gae(rewards, values, dones, cfg.gamma, cfg.gae_lambda)
        if adv.numel() > 1 and adv.std() > 1e-8:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        mb = cfg.minibatch_steps if cfg.minibatch_steps > 0 else T
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(T).tolist() if mb < T else list(range(T))
            for start in range(0, T, mb):
                chunk = perm[start:start + mb]
                self.opt_actor.zero_grad()
                pg = torch.tensor(0.0, device=self.device)
                ent = torch.tensor(0.0, device=self.device)
                kls, clips = [], []
                for k in chunk:
                    if k in buf['veh']:
                        o, r_, a_, old = buf['veh'][k]
                        mu, std = self.actor_v(o, r_)
                        std = torch.clamp(std, cfg.std_min, cfg.std_max)
                        dist = Normal(mu, std)
                        new = dist.log_prob(a_)
                        ratio = torch.exp(new - old)
                        s1 = ratio * adv[k]
                        s2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[k]
                        pg = pg - torch.min(s1, s2).mean()
                        ent = ent - dist.entropy().mean()
                        kls.append(float((old - new).mean()))
                        clips.append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
                    if k in buf['sig']:
                        o, a_, old = buf['sig'][k]
                        dist = Categorical(logits=self.actor_s(o))
                        new = dist.log_prob(a_)
                        ratio = torch.exp(new - old)
                        s1 = ratio * adv[k]
                        s2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[k]
                        pg = pg - torch.min(s1, s2).mean()
                        ent = ent - dist.entropy().mean()
                        kls.append(float((old - new).mean()))
                        clips.append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
                loss = (pg + cfg.entropy_coef * ent) / float(len(chunk))
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(self.actor_v.parameters()) + list(self.actor_s.parameters()), cfg.grad_clip)
                    self.opt_actor.step()
                    self.opt_steps += 1
                    diag['updates'] += 1
                if kls:
                    diag['kl'].append(float(np.mean(kls)))
                    diag['clipfrac'].append(float(np.mean(clips)))
                self.opt_critic.zero_grad()
                vhat = torch.stack([self.critic(buf['ents'][k]) for k in chunk]).reshape(-1)
                v_loss = F.mse_loss(vhat, ret[chunk].detach())
                v_loss.backward()
                self.opt_critic.step()
                diag['v_loss'].append(float(v_loss))

    # ------------------------------------------------------------------ episode
    def run_episode(self, seed, max_steps, mode, learn=False):
        """One episode. mode='train' learns; 'sampled'/'deterministic' are evaluations."""
        env = self.env
        env.seed = seed
        obs = env.reset()
        self.role_manager.role = {}
        buf = dict(veh={}, sig={}, val=[], rew=[], done=[], ents=[])
        stats = dict(halting=[], speed=[], waiting=[])
        episode_return = 0.0
        diag = dict(updates=0, kl=[], clipfrac=[], v_loss=[])
        arrived_total = teleport_total = 0
        actual_steps = 0
        try:
            for t in range(max_steps):
                actual_steps = t + 1
                rec = self._act(obs, mode)
                next_obs, metrics, reward = env.step(rec['sig_actions'], rec['veh_actions'])
                episode_return += reward
                stats['halting'].append(metrics['halted'])
                stats['speed'].append(metrics['avg_speed'])
                stats['waiting'].append(metrics['avg_waiting'])
                arrived_total = metrics.get('arrived_total', 0)
                teleport_total = metrics.get('teleport_total', 0)
                done = ((t + 1 >= max_steps)
                        or (metrics['halted'] > 50 * metrics.get('n_junctions', 2) and t > 50)
                        or (metrics['n_vehicles'] == 0 and t > 50))
                if learn:
                    ents = self._build_entities(rec['vobs'], rec['sobs'])
                    with torch.no_grad():
                        buf['val'].append(self.critic(ents))
                    buf['ents'].append(ents.detach())
                    k = len(buf['rew'])
                    if rec['v'] is not None:
                        buf['veh'][k] = rec['v'][:4]
                    if rec['s'] is not None:
                        buf['sig'][k] = rec['s']
                    buf['rew'].append(torch.tensor([[reward]], dtype=torch.float32, device=self.device))
                    buf['done'].append(torch.tensor([[1.0 if done else 0.0]], dtype=torch.float32,
                                                    device=self.device))
                obs = next_obs
                if learn and ((t + 1) % self.cfg.rollout_T == 0 or done) and buf['rew']:
                    self._update(buf, obs, diag)
                    buf = dict(veh={}, sig={}, val=[], rew=[], done=[], ents=[])
                if done:
                    break
        finally:
            try:
                meter_row = env.meter.summary()
            except Exception:
                meter_row = {}
            tripinfo = env.close()
        hours = actual_steps * env.action_repeat / 3600.0
        out = dict(
            seed=seed, mode=mode, steps=actual_steps, episode_return=float(episode_return),
            avg_speed=float(np.mean(stats['speed'])) if stats['speed'] else 0.0,
            avg_halting=float(np.mean(stats['halting'])) if stats['halting'] else 0.0,
            avg_waiting=float(np.mean(stats['waiting'])) if stats['waiting'] else 0.0,
            arrived=arrived_total, teleports=teleport_total,
            throughput=arrived_total / hours if hours > 0 else 0.0,
        )
        out.update(meter_row)
        if tripinfo:
            out['duration_mean'] = float(tripinfo.get('duration_mean', 0.0))
            out['timeloss_mean'] = float(tripinfo.get('timeLoss_mean', 0.0))
            out['trips_completed'] = int(tripinfo.get('arrived', 0))
        if learn:
            out['updates'] = diag['updates']
            out['approx_kl'] = float(np.mean(diag['kl'])) if diag['kl'] else 0.0
            out['clip_frac'] = float(np.mean(diag['clipfrac'])) if diag['clipfrac'] else 0.0
            out['value_loss'] = float(np.mean(diag['v_loss'])) if diag['v_loss'] else 0.0
            out['opt_steps_total'] = self.opt_steps
        return out

    # ------------------------------------------------------------------ training
    def save(self, path, episode, history):
        torch.save({'episode': episode, 'actor_v_state': self.actor_v.state_dict(),
                    'actor_s_state': self.actor_s.state_dict(),
                    'critic_state': self.critic.state_dict(), 'history': history,
                    'config': asdict(self.cfg), 'opt_steps': self.opt_steps}, path)

    def load(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.actor_v.load_state_dict(ck['actor_v_state'])
        self.actor_s.load_state_dict(ck['actor_s_state'])
        if 'critic_state' in ck:
            self.critic.load_state_dict(ck['critic_state'])
        return ck

    def train(self, episodes, max_steps, out_dir, seed, ckpt_interval=20, log=print):
        out = Path(out_dir)
        (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
        history = []
        self.save(out / 'checkpoints' / 'ep0000.pt', 0, history)
        t0 = time.time()
        for ep in range(episodes):
            frac = 1.0 - 0.9 * ep / max(1, episodes - 1)          # linear decay to 10% of the learning rate
            for g in self.opt_actor.param_groups:
                g['lr'] = self.cfg.actor_lr * frac
            self.opt_critic.param_groups[0]['lr'] = self.cfg.critic_lr * frac
            res = self.run_episode(seed * 1000 + ep * 100, max_steps, 'train', learn=True)
            res['episode'] = ep + 1
            history.append(res)
            if (ep + 1) % 5 == 0 or ep == 0:
                log(f"[TRAIN ep{ep+1}/{episodes}] speed={res['avg_speed']:.3f} "
                    f"wait={res['avg_waiting']:.2f} halt={res['avg_halting']:.2f} "
                    f"ret={res['episode_return']:.1f} arr={res['arrived']} upd={res['updates']} "
                    f"kl={res['approx_kl']:.4f} clip={res['clip_frac']:.3f} ({time.time()-t0:.0f}s)")
            if (ep + 1) % ckpt_interval == 0:
                self.save(out / 'checkpoints' / f'ep{ep+1:04d}.pt', ep + 1, history)
            (out / 'history.json').write_text(json.dumps(history, indent=1))
        self.save(out / 'checkpoints' / 'final.pt', episodes, history)
        return history
