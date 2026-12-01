"""Batched-ensemble PPO (1 Dec 2026, the EvoDex-style baseline): E independent policies -- one per design -- trained in one
process on one GPU, every layer a batched matmul over stacked [E, in, out] weights, so 16 designs x 2,048 envs run as one
[E, 2048, ...] batch with no parameter sharing and no gradient coupling between designs.

Per design: actor MLP [512, 256, 128] (ELU) -> mean, a state-independent log-std per action dim; a SEPARATE critic MLP of
the same shape on the privileged state (the asymmetric actor-critic every run in this repo uses); running obs / state /
value normalisation; PPO with clipped surrogate (0.2), clipped value loss (coef 4), no entropy, a small bounds loss on the
mean (rl_games' default), GAE (gamma 0.99, lambda 0.95), 5 epochs x 1 minibatch (the design's whole rollout, accumulated in
chunks so memory stays bounded -- the gradient is the full-batch one), per-design gradient-norm clip 1.0 and a per-design
adaptive-KL learning rate (target 0.02; x1.5 / /1.5 between 1e-6 and 1e-3, rl_games' rule). Action dims a design does not
have (ghost joint slots, the locked wrist rotations) are masked: zero mean, excluded from log-probs and KL."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------ ensemble layers
class EnsembleMLP(torch.nn.Module):
    def __init__(self, E: int, d_in: int, hidden: tuple, d_out: int, out_gain: float = 0.01):
        super().__init__()
        dims = [d_in, *hidden, d_out]
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for k, (i, o) in enumerate(zip(dims[:-1], dims[1:])):
            w = torch.empty(E, i, o)
            gain = out_gain if k == len(dims) - 2 else math.sqrt(2.0)
            for e in range(E):                                   # orthogonal init per design, as rl_games' MLPs
                torch.nn.init.orthogonal_(w[e].T, gain=gain)
            self.W.append(torch.nn.Parameter(w))
            self.b.append(torch.nn.Parameter(torch.zeros(E, 1, o)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # x: [E, B, d_in]
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, w)
            if k < len(self.W) - 1:
                x = F.elu(x)
        return x


class RunningMeanStd(torch.nn.Module):
    """Per-design running mean / variance over the last dims: shape [E, *feat]."""

    def __init__(self, shape: tuple, eps: float = 1e-5, clip: float = 5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.full((shape[0],), 1e-4))
        self.eps, self.clip = eps, clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:                     # x: [E, B, *feat]
        bm, bv, n = x.mean(1), x.var(1, unbiased=False), x.shape[1]
        c = self.count.view(-1, *([1] * (bm.dim() - 1)))
        delta, tot = bm - self.mean, c + n
        self.mean += delta * n / tot
        self.var = (self.var * c + bv * n + delta ** 2 * c * n / tot) / tot
        self.count += n

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean.unsqueeze(1)) / torch.sqrt(self.var.unsqueeze(1) + self.eps)).clamp(-self.clip, self.clip)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sqrt(self.var.unsqueeze(1) + self.eps) + self.mean.unsqueeze(1)


class EnsembleAdam:
    """Adam over parameters whose dim 0 is the design, with a per-design learning rate [E]."""

    def __init__(self, params, E: int, betas=(0.9, 0.999), eps=1e-8):
        self.params = [p for p in params if p.requires_grad]
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t, self.betas, self.eps, self.E = 0, betas, eps, E

    @torch.no_grad()
    def step(self, lr: torch.Tensor) -> None:                     # lr: [E]
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            step = (m / c1) / (torch.sqrt(v / c2) + self.eps)
            p.sub_(lr.view(-1, *([1] * (p.dim() - 1))) * step)

    def state_dict(self) -> dict:
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, d: dict) -> None:
        self.m, self.v, self.t = d["m"], d["v"], d["t"]


# ------------------------------------------------------------------------------------------------ the agent
@dataclass
class PPOCfg:
    hidden: tuple = (512, 256, 128)
    lr: float = 5e-4
    lr_min: float = 1e-6
    lr_max: float = 1e-3
    kl_target: float = 0.02
    clip: float = 0.2
    epochs: int = 5
    value_coef: float = 4.0
    entropy_coef: float = 0.0
    bounds_coef: float = 1e-4
    gamma: float = 0.99
    lam: float = 0.95
    grad_clip: float = 1.0
    init_log_std: float = 0.0
    chunk: int = 8192                     # samples per design per forward/backward chunk (memory only; full-batch grad)


class EnsembleAgent(torch.nn.Module):
    def __init__(self, E: int, d_obs: int, d_state: int, n_act: int, act_mask: torch.Tensor, cfg: PPOCfg):
        super().__init__()
        self.E, self.cfg = E, cfg
        self.actor = EnsembleMLP(E, d_obs, cfg.hidden, n_act)
        self.critic = EnsembleMLP(E, d_state, cfg.hidden, 1, out_gain=1.0)
        self.log_std = torch.nn.Parameter(torch.full((E, 1, n_act), cfg.init_log_std))
        self.obs_rms = RunningMeanStd((E, d_obs))
        self.state_rms = RunningMeanStd((E, d_state))
        self.value_rms = RunningMeanStd((E, 1), clip=1e9)
        self.register_buffer("act_mask", act_mask.float().view(E, 1, n_act))   # 1 = a real action dim
        self.register_buffer("lr", torch.full((E,), cfg.lr))

    def dist(self, obs_n: torch.Tensor):
        mu = self.actor(obs_n) * self.act_mask
        return mu, self.log_std.expand_as(mu)

    def logp(self, a, mu, log_std):
        z = (a - mu) / torch.exp(log_std)
        lp = -0.5 * z ** 2 - log_std - 0.5 * math.log(2 * math.pi)
        return (lp * self.act_mask).sum(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, state: torch.Tensor, update_rms: bool = True, deterministic: bool = False):
        """obs [E, n, d_obs], state [E, n, d_state] -> action [E, n, A] (ghost dims 0), logp [E, n], value [E, n] (raw),
        mean [E, n, A]."""
        if update_rms:
            self.obs_rms.update(obs); self.state_rms.update(state)
        mu, ls = self.dist(self.obs_rms.normalize(obs))
        a = mu if deterministic else mu + torch.exp(ls) * torch.randn_like(mu) * self.act_mask
        v = self.value_rms.denormalize(self.critic(self.state_rms.normalize(state)))[..., 0]
        return a, self.logp(a, mu, ls), v, mu

    @torch.no_grad()
    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_rms.denormalize(self.critic(self.state_rms.normalize(state)))[..., 0]

    def update(self, roll: dict, opt: EnsembleAdam) -> dict:
        """roll: obs [T,E,n,Do], state [T,E,n,Ds], act / mu [T,E,n,A], logp/val/rew/done/trunc [T,E,n], last_val [E,n],
        log_std [E,A] (the rollout's)."""
        c = self.cfg
        T, E, n = roll["rew"].shape
        # GAE, with rl_games' value bootstrap on time-outs (r += gamma * V(s) when the episode was truncated)
        rew = roll["rew"] + c.gamma * roll["val"] * roll["trunc"]
        adv = torch.zeros_like(rew)
        last = torch.zeros(E, n, device=rew.device)
        nxt = roll["last_val"]
        for t in reversed(range(T)):
            nonterm = 1.0 - roll["done"][t]
            delta = rew[t] + c.gamma * nxt * nonterm - roll["val"][t]
            last = delta + c.gamma * c.lam * nonterm * last
            adv[t] = last
            nxt = roll["val"][t]
        ret = adv + roll["val"]
        # flatten each design's rollout: [E, T*n, ...]
        f = lambda x: x.transpose(0, 1).reshape(E, T * n, *x.shape[3:])            # noqa: E731
        obs, state, act, old_mu = f(roll["obs"]), f(roll["state"]), f(roll["act"]), f(roll["mu"])
        old_ls = roll["log_std"].view(E, 1, -1)                                    # the rollout's log-std [E, 1, A]
        old_lp, old_v, ret, adv = f(roll["logp"]), f(roll["val"]), f(ret), f(adv)
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
        self.value_rms.update(ret.unsqueeze(-1))
        ret_n = self.value_rms.normalize(ret.unsqueeze(-1))[..., 0]
        old_v_n = self.value_rms.normalize(old_v.unsqueeze(-1))[..., 0]
        obs_n, state_n = self.obs_rms.normalize(obs), self.state_rms.normalize(state)
        N = T * n
        params = list(self.parameters())
        stats = {k: torch.zeros(E, device=rew.device) for k in ("pi_loss", "v_loss", "kl", "clipfrac")}
        for ep in range(c.epochs):
            for p in params:
                p.grad = None
            kl_sum = torch.zeros(E, device=rew.device)
            for s in range(0, N, c.chunk):
                sl = slice(s, min(N, s + c.chunk)); w = (sl.stop - sl.start) / N
                mu, ls = self.dist(obs_n[:, sl])
                lp = self.logp(act[:, sl], mu, ls)
                ratio = torch.exp(lp - old_lp[:, sl])
                a_ = adv[:, sl]
                pi = -torch.min(ratio * a_, ratio.clamp(1 - c.clip, 1 + c.clip) * a_).mean(1)
                v = self.critic(state_n[:, sl])[..., 0]
                vc = old_v_n[:, sl] + (v - old_v_n[:, sl]).clamp(-c.clip, c.clip)
                vl = torch.max((v - ret_n[:, sl]) ** 2, (vc - ret_n[:, sl]) ** 2).mean(1)
                bounds = ((F.relu(mu - 1.1) ** 2 + F.relu(-1.1 - mu) ** 2) * self.act_mask).sum(-1).mean(1)
                loss = (pi + c.value_coef * vl + c.bounds_coef * bounds) * w                       # [E]
                loss.sum().backward()                    # designs share no parameters: each gets its own gradient
                with torch.no_grad():
                    # analytic KL(rollout policy || current policy), summed over real action dims (rl_games' policy_kl)
                    so, sn = torch.exp(old_ls), torch.exp(ls)
                    kl_d = ls - old_ls + (so ** 2 + (old_mu[:, sl] - mu) ** 2) / (2 * sn ** 2) - 0.5
                    kl_sum += (kl_d * self.act_mask).sum(-1).mean(1) * w
                    stats["clipfrac"] += ((ratio - 1).abs() > c.clip).float().mean(1) * w / c.epochs
                    stats["pi_loss"] += pi * w / c.epochs; stats["v_loss"] += vl * w / c.epochs
            with torch.no_grad():                         # per-design gradient-norm clip
                gn = torch.sqrt(sum((p.grad.reshape(E, -1) ** 2).sum(1) for p in params if p.grad is not None))
                scale = (c.grad_clip / (gn + 1e-6)).clamp(max=1.0)
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(scale.view(-1, *([1] * (p.dim() - 1))))
            opt.step(self.lr)
            with torch.no_grad():                         # adaptive-KL lr per design (rl_games' rule)
                kl = kl_sum.abs()
                self.lr = torch.where(kl > 2 * c.kl_target, self.lr / 1.5, torch.where(kl < 0.5 * c.kl_target, self.lr * 1.5, self.lr))
                self.lr.clamp_(c.lr_min, c.lr_max)
                stats["kl"] += kl / c.epochs
        stats["lr"] = self.lr.clone(); stats["std"] = (torch.exp(self.log_std)[:, 0] * self.act_mask[:, 0]).sum(-1) / self.act_mask[:, 0].sum(-1)
        return stats

    def design_state(self, e: int) -> dict:
        """One design's policy (actor, log-std, obs normaliser, action mask) as plain tensors, for later fine-tune / eval."""
        return {"actor_W": [w[e].detach().cpu() for w in self.actor.W], "actor_b": [b[e].detach().cpu() for b in self.actor.b],
                "critic_W": [w[e].detach().cpu() for w in self.critic.W], "critic_b": [b[e].detach().cpu() for b in self.critic.b],
                "log_std": self.log_std[e].detach().cpu(), "obs_mean": self.obs_rms.mean[e].cpu(), "obs_var": self.obs_rms.var[e].cpu(),
                "state_mean": self.state_rms.mean[e].cpu(), "state_var": self.state_rms.var[e].cpu(),
                "value_mean": self.value_rms.mean[e].cpu(), "value_var": self.value_rms.var[e].cpu(),
                "act_mask": self.act_mask[e, 0].cpu(), "hidden": list(self.cfg.hidden)}


__all__ = ["EnsembleMLP", "RunningMeanStd", "EnsembleAdam", "PPOCfg", "EnsembleAgent"]
