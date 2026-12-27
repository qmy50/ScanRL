"""Time-major recurrent PPO, with asymmetric critic and deployment-compatible actor."""
import math
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from .visual_student import VisualGRUStudent


def replay(actor, proprio, depth, initial, done):
    """Split only on steps where some env resets. No padding or shuffled time steps."""
    t, n, _ = proprio.shape
    x = actor.encode(proprio.flatten(0, 1), depth.flatten(0, 1)).reshape(t, n, -1)
    boundaries = (done[:-1].any(1).nonzero().flatten() + 1).tolist()
    h, begin, outputs = initial, 0, []
    for end in boundaries + [t]:
        features, h = actor.gru(x[begin:end], h)
        outputs.append(features)
        h = h * (~done[end-1])[None, :, None]
        begin = end
    return actor.actor(torch.cat(outputs))


def gae(reward, done, values, last_value, gamma=.99, lam=.95):
    # reward already includes bootstrap from the pre-reset critic for timeouts.
    adv = torch.empty_like(reward)
    running = torch.zeros_like(last_value)
    for i in reversed(range(len(reward))):
        running = reward[i] - values[i] + gamma * (~done[i]) * (last_value + lam * running)
        adv[i] = running
        last_value = values[i]
    return adv


class VisualPPO:
    def __init__(self, dim, device, args, state):
        self.device, self.args = device, args
        self.entropy_coef = .0002 if args.v2 else .001
        self.std_floor = .015 if args.v2 else .025
        self.actor = VisualGRUStudent().to(device)
        self.actor.load_state_dict(state["model_state_dict"], strict=True)
        self.critic = nn.Sequential(nn.Linear(dim, 512), nn.ELU(), nn.Linear(512, 256),
                                    nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).to(device)
        self.log_std = nn.Parameter(torch.full((12,), math.log(args.std), device=device))
        self.actor_opt = torch.optim.Adam([
            {"params": self.actor.depth_encoder.parameters(), "lr": 3e-6},
            {"params": self.actor.gru.parameters()},
            {"params": self.actor.actor.parameters()},
            {"params": [self.log_std]}], lr=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        if args.resume:
            self.critic.load_state_dict(state["critic"])
            self.log_std.data.copy_(state["log_std"])
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])

        if args.v2:
            # Adam.load_state_dict restores old learning rates too. Apply the profile last.
            for group, lr in zip(self.actor_opt.param_groups, (1e-6, 5e-6, 1e-5, 1e-5), strict=True):
                group["lr"] = lr
            if args.resume and state.get("version", 1) == 1:
                # Reset only the exploration parameter and its stale Adam moments once.
                with torch.no_grad():
                    self.log_std.fill_(math.log(args.std))
                self.actor_opt.state.pop(self.log_std, None)
            print(f"[V2] actor lr={[g['lr'] for g in self.actor_opt.param_groups]} "
                  f"std={self.log_std.detach().exp().mean().item():.6f} floor={self.std_floor} "
                  f"entropy={self.entropy_coef}", flush=True)

    def checkpoint(self):
        return dict(model_state_dict=self.actor.state_dict(), critic=self.critic.state_dict(),
                    log_std=self.log_std.detach(), actor_opt=self.actor_opt.state_dict(),
                    critic_opt=self.critic_opt.state_dict())

    @torch.no_grad()
    def collect(self, env, obs, steps, evaluate=False):
        n = env.num_envs
        h = self.actor.hidden
        initial = torch.zeros(1, n, 256, device=self.device) if h is None else h.clone()
        buf = {k: torch.empty((steps, *v.shape), device=self.device) for k, v in obs.items()}
        for name in ("mu", "action"):
            buf[name] = torch.empty(steps, n, 12, device=self.device)
        buf["reward"] = torch.empty(steps, n, device=self.device)
        buf["raw_reward"] = torch.empty_like(buf["reward"])
        buf["done"] = torch.empty(steps, n, dtype=torch.bool, device=self.device)
        std = self.log_std.exp()
        for i in range(steps):
            for k, v in obs.items():
                buf[k][i].copy_(v)
            mu = self.actor.act_inference(obs["student"], obs["depth"])
            act = mu if evaluate else mu + std * torch.randn_like(mu)
            buf["mu"][i], buf["action"][i] = mu, act
            obs, reward, term, timeout, _ = env.step(act)
            done = term | timeout
            buf["raw_reward"][i] = reward
            buf["reward"][i] = reward + .99 * (timeout & ~term) * self.critic(env.terminal_critic).squeeze(-1)
            buf["done"][i] = done
            self.actor.hidden = self.actor.hidden.masked_fill(done[None, :, None], 0.)
        buf["value"] = self.critic(buf["critic"]).squeeze(-1)
        adv = gae(buf["reward"], buf["done"], buf["value"], self.critic(obs["critic"]).squeeze(-1))
        buf["return"] = adv + buf["value"]
        buf["adv"] = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        return obs, buf, initial

    def update(self, buf, initial, warmup):
        args = self.args
        old_std = self.log_std.detach().exp()
        n = initial.shape[1]
        critic_losses, policy_losses, kls = [], [], []
        stop = warmup
        for _ in range(args.epochs):
            for idx in torch.randperm(n, device=self.device).chunk(min(args.batches, n)):
                value = self.critic(buf["critic"][:, idx]).squeeze(-1)
                old, target = buf["value"][:, idx], buf["return"][:, idx]
                clipped = old + (value - old).clamp(-.15, .15)
                vf = torch.maximum((value-target).square(), (clipped-target).square()).mean()
                self.critic_opt.zero_grad(set_to_none=True)
                vf.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
                self.critic_opt.step()
                critic_losses.append(vf.detach())
                if stop:
                    continue
                mu = replay(self.actor, buf["student"][:, idx], buf["depth"][:, idx],
                            initial[:, idx], buf["done"][:, idx])
                old_dist = Normal(buf["mu"][:, idx], old_std, validate_args=False)
                dist = Normal(mu, self.log_std.exp(), validate_args=False)
                kl = kl_divergence(old_dist, dist).sum(-1).mean().detach()
                kls.append(kl)
                if kl.item() > .015:
                    stop = True
                    continue
                act, adv = buf["action"][:, idx], buf["adv"][:, idx]
                ratio = (dist.log_prob(act) - old_dist.log_prob(act)).sum(-1).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(.85, 1.15) * adv).mean()
                loss = loss - self.entropy_coef * dist.entropy().sum(-1).mean()
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), self.log_std], 1., error_if_nonfinite=True)
                self.actor_opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(math.log(self.std_floor), math.log(.25))
                policy_losses.append(loss.detach())
        def mean(values):
            return torch.stack(values).mean().item() if values else 0.
        return dict(value=mean(critic_losses), policy=mean(policy_losses), kl=mean(kls),
                    actor_steps=len(policy_losses), std=self.log_std.detach().exp().mean().item())
