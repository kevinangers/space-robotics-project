"""
PPO training for the Bennu short-hop task (env.BennuHopEnv), CPU only.

Asymmetric actor-critic: the actor sees env.actor_keys (set by the ablation switches),
the critic always sees everything, including the true contact and gravity parameters.
Experience comes from asynchronous worker processes (env.ParallelEnvs): each worker is
handed its next action as soon as its own hop finishes.

    python proj2/train.py --name full --workers 10 --hops 200000 --hours 10
    python proj2/train.py --name no_wheels --no-wheels ...
    python proj2/train.py --name no_heightmap --no-heightmap ...
    python proj2/train.py --name no_history --no-history ...
    python proj2/train.py --name privileged --privileged ...
    python proj2/train.py --name no_noise --no-noise ...        (no actuation errors)

Writes proj2/out/runs/<name>/: config.json, log.csv (one row per update), policy.pt
(latest), policy_<hops>.pt (every --save-every updates). Training stops at --hops or
--hours, whichever comes first, and always saves on exit (also on Ctrl-C).

Videos: before training, every --video-every updates and at the end, render_policy.py
runs in the background and writes videos/<checkpoint>.mp4 (same missions every time;
output in videos/render.log). A video is skipped if the previous one is still rendering.
--video-every 0 turns this off.
"""
import argparse
import csv
import dataclasses
import json
import os
import subprocess
import sys
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env import MISSIONS, EnvConfig, ParallelEnvs, ActuationNoise, HMAP_SIZE, HISTORY   # noqa: E402

ACT_DIM = 5
RUNS = os.path.join(HERE, "out", "runs")


# --- observation encoding -------------------------------------------------------------
VEC_DIMS = {"budget": 2, "goal": 2, "gravity": 3, "history": HISTORY * 9, "privileged": 4}


def encode(obs_list, keys):
    """List of observation dicts -> (vec [N, D], img [N, 2, H, H] or None), roughly unit scale."""
    vec = []
    for k in keys:
        if k in ("heightmap", "mask"):
            continue
        x = np.stack([o[k] for o in obs_list]).astype(np.float32)
        if k == "goal":
            x = x / 2.0
        elif k == "history":
            x = x.copy()
            x[:, :, 5] /= 3.0                        # bounces
            x = x.reshape(len(obs_list), -1)
        elif k == "privileged":
            x = x * np.array([1, 1, 1, 1 / 20], np.float32)
        vec.append(x)
    vec = torch.from_numpy(np.concatenate(vec, axis=1))
    img = None
    if "heightmap" in keys:
        img = np.stack([np.stack([o["heightmap"] / 0.3, o["mask"]]) for o in obs_list]).astype(np.float32)
        img = torch.from_numpy(img)
    return vec, img


class Encoder(nn.Module):
    def __init__(self, keys, hidden=256):
        super().__init__()
        self.keys = list(keys)
        vec_dim = sum(VEC_DIMS[k] for k in self.keys if k in VEC_DIMS)
        self.cnn = None
        img_dim = 0
        if "heightmap" in self.keys:
            self.cnn = nn.Sequential(                       # 40x40 -> 20 -> 10 -> 5
                nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * (HMAP_SIZE // 8) ** 2, 128), nn.ELU())
            img_dim = 128
        self.mlp = nn.Sequential(nn.Linear(vec_dim + img_dim, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU())

    def forward(self, vec, img):
        x = vec if self.cnn is None else torch.cat([vec, self.cnn(img)], dim=1)
        return self.mlp(x)


class ActorCritic(nn.Module):
    def __init__(self, actor_keys, critic_keys):
        super().__init__()
        self.actor_keys, self.critic_keys = list(actor_keys), list(critic_keys)
        self.actor = Encoder(actor_keys)
        self.mu = nn.Linear(256, ACT_DIM)
        nn.init.zeros_(self.mu.bias)
        self.mu.weight.data *= 0.01
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.5))
        self.critic = Encoder(critic_keys)
        self.v = nn.Linear(256, 1)

    def dist(self, vec, img):
        mean = self.mu(self.actor(vec, img))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, vec, img):
        return self.v(self.critic(vec, img)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        va, ia = encode([obs], self.actor_keys)
        vc, ic = encode([obs], self.critic_keys)
        d = self.dist(va, ia)
        a = d.mean if deterministic else d.sample()
        return a[0].numpy(), float(d.log_prob(a).sum(-1)[0]), float(self.value(vc, ic)[0])

    @torch.no_grad()
    def values(self, obs_list):
        return self.value(*encode(obs_list, self.critic_keys)).numpy()


def load_policy(run_dir, file="policy.pt"):
    """(model, EnvConfig) from a run directory."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    env_cfg = env_config_from_dict(cfg["env"])
    model = ActorCritic(cfg["actor_keys"], cfg["critic_keys"])
    model.load_state_dict(torch.load(os.path.join(run_dir, file), map_location="cpu"))
    model.eval()
    return model, env_cfg


def env_config_from_dict(d):
    d = dict(d)
    d["noise"] = ActuationNoise(**d["noise"])
    for k in ("sites", "goal_range", "e_range", "mu_range", "g_scale_range"):
        d[k] = tuple(tuple(x) if isinstance(x, list) else x for x in d[k])
    return EnvConfig(**d)


# --- PPO ------------------------------------------------------------------------------
def gae(rewards, values, dones, bootstrap, gamma, lam):
    adv = np.zeros(len(rewards), np.float32)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_v = bootstrap if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + np.asarray(values, np.float32)


def ppo_update(model, opt, batch, args):
    obs, acts, logp_old, adv, ret = batch
    va, ia = encode(obs, model.actor_keys)
    vc, ic = encode(obs, model.critic_keys)
    acts = torch.as_tensor(np.array(acts), dtype=torch.float32)
    logp_old = torch.as_tensor(np.array(logp_old), dtype=torch.float32)
    adv = torch.as_tensor(adv)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = torch.as_tensor(ret)
    n = len(obs)
    stats = []
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        for s in range(0, n, args.minibatch):
            idx = perm[s:s + args.minibatch]
            d = model.dist(va[idx], None if ia is None else ia[idx])
            logp = d.log_prob(acts[idx]).sum(-1)
            ratio = (logp - logp_old[idx]).exp()
            pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
            v = model.value(vc[idx], None if ic is None else ic[idx])
            vf = ((v - ret[idx]) ** 2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kl = (logp_old[idx] - logp).mean().item()
            stats.append((pg.item(), vf.item(), ent.item(), kl))
        if args.target_kl:
            with torch.no_grad():
                # Full rollout, measured after this epoch, including any in-flight samples.
                log_ratio = model.dist(va, ia).log_prob(acts).sum(-1) - logp_old
                approx_kl = (log_ratio.expm1() - log_ratio).mean().item()
                if approx_kl >= args.target_kl:
                    break
    return (*np.mean(stats, axis=0), epoch + 1, approx_kl if args.target_kl else float("nan"))


# --- videos -----------------------------------------------------------------------------
class VideoJobs:
    """Runs render_policy.py in its own process, one at a time, so that rendering never
    blocks or crashes training."""

    def __init__(self, run_dir):
        self.run_dir, self.proc, self.name = run_dir, None, None
        os.makedirs(os.path.join(run_dir, "videos"), exist_ok=True)

    def start(self, checkpoint):
        if self.proc is not None and self.proc.poll() is None:
            print(f"video of {checkpoint} skipped: {self.name} is still rendering", flush=True)
            return
        self.report()
        self.name = checkpoint
        with open(os.path.join(self.run_dir, "videos", "render.log"), "a") as f:
            # own session: Ctrl-C on the trainer does not kill a half-finished video
            self.proc = subprocess.Popen(
                [sys.executable, "-u", os.path.join(HERE, "render_policy.py"),
                 "--run", os.path.abspath(self.run_dir), "--checkpoint", checkpoint],
                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

    def report(self):
        if self.proc is not None and self.proc.poll() not in (None, 0):
            print(f"video of {self.name} failed; see {self.run_dir}/videos/render.log", flush=True)
        self.proc = None

    def wait(self, timeout=1800):
        if self.proc is None:
            return
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            print(f"video of {self.name} is still rendering; not waiting for it", flush=True)
            return
        self.report()


# --- main loop --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", choices=MISSIONS, default="primary")
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--hops", type=int, default=200_000, help="total environment steps (hops)")
    ap.add_argument("--hours", type=float, default=1e9, help="wall-clock limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebound-aware", action="store_true", help="gate attitude control during rebounds")
    ap.add_argument("--residual", action="store_true", help="learn a correction to the tuned baseline")
    ap.add_argument("--no-wheels", action="store_true")
    ap.add_argument("--no-heightmap", action="store_true")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--privileged", action="store_true")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--batch", type=int, default=1024, help="hops per PPO update")
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--save-every", type=int, default=20, help="updates between kept checkpoints")
    ap.add_argument("--video-every", type=int, default=20, help="updates between videos, 0 for none")
    ap.add_argument("--init-std", type=float, default=np.exp(-0.5), help="initial policy std, before clipping")
    ap.add_argument("--residual-scale", type=float, default=0.25)
    ap.add_argument("--target-kl", type=float, default=0., help="stop PPO epochs after reaching this approximate KL, 0 disables")
    args = ap.parse_args()
    if not (0 < args.init_std < np.inf and 0 < args.residual_scale <= 1 and 0 <= args.target_kl < np.inf):
        ap.error("Invalid init-std, residual-scale or target-kl")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)                     # leave the cores to the simulation workers
    cfg = EnvConfig(**MISSIONS[args.mission], use_wheels=not args.no_wheels, use_heightmap=not args.no_heightmap,
                    rebound_aware=args.rebound_aware and not args.no_wheels,
                    use_history=not args.no_history, privileged_actor=args.privileged, residual=args.residual,
                    residual_scale=args.residual_scale,
                    noise=ActuationNoise.none() if args.no_noise else ActuationNoise())
    out = os.path.join(RUNS, args.name)
    os.makedirs(out, exist_ok=True)

    envs = ParallelEnvs(args.workers, cfg, seed=args.seed * 100_000)
    from env import BennuHopEnv
    probe = BennuHopEnv.__new__(BennuHopEnv)
    BennuHopEnv.__init__(probe, cfg)                # only for the key lists
    model = ActorCritic(probe.actor_keys, probe.critic_keys)
    with torch.no_grad():
        model.log_std.fill_(float(np.log(args.init_std)))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    json.dump(dict(args=vars(args), env=dataclasses.asdict(cfg), actor_keys=probe.actor_keys,
                   critic_keys=probe.critic_keys), open(os.path.join(out, "config.json"), "w"), indent=1)
    print(f"[{args.name}] actor keys {probe.actor_keys}; {args.workers} workers; "
          f"{sum(p.numel() for p in model.parameters())} parameters")

    log_f = open(os.path.join(out, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["update", "hops", "episodes", "wall_h", "return", "success", "final_dist",
                  "hops_per_ep", "fail", "pg_loss", "vf_loss", "entropy", "kl", "std", "hops_per_s",
                  "epochs_used", "end_kl", "std_x", "std_y", "std_el", "std_tilt", "std_yaw"])

    videos = VideoJobs(out) if args.video_every > 0 else None
    if videos:                                    # the untrained policy, for comparison
        torch.save(model.state_dict(), os.path.join(out, "policy_0.pt"))
        videos.start("policy_0.pt")

    t_start = time.time()
    cur = envs.reset()
    traj = [[] for _ in range(args.workers)]
    pending = {}
    segments, n_seg = [], 0
    ep_ret = np.zeros(args.workers)
    recent = deque(maxlen=200)                    # (return, success, final_dist, hops, fail)
    hops, episodes, update = 0, 0, 0

    def send(i):
        a, logp, v = model.act(cur[i])
        pending[i] = (cur[i], a, logp, v)
        envs.step_async(i, a)

    for i in range(args.workers):
        send(i)
    try:
        while hops < args.hops and (time.time() - t_start) / 3600 < args.hours:
            for i, (nobs, r, done, info) in envs.wait():
                o, a, logp, v = pending.pop(i)
                traj[i].append((o, a, logp, v, r, done))
                hops += 1
                ep_ret[i] += r
                if done:
                    boot = float(model.values([info["final_obs"]])[0]) if info["truncated"] else 0.0
                    segments.append((traj[i], boot))
                    n_seg += len(traj[i])
                    traj[i] = []
                    recent.append((ep_ret[i], info["success"], info["distance"], info["hops"], info["fail"]))
                    ep_ret[i] = 0.0
                    episodes += 1
                cur[i] = nobs
                send(i)

            if n_seg + sum(len(t) for t in traj) < args.batch:
                continue
            # cut the unfinished trajectories, bootstrapping from the state of their in-flight hop
            for i in range(args.workers):
                if traj[i]:
                    segments.append((traj[i], float(model.values([pending[i][0]])[0])))
                    traj[i] = []
            obs, acts, logps, advs, rets = [], [], [], [], []
            for seg, boot in segments:
                o, a, lp, v, r, d = zip(*seg)
                adv, ret = gae(r, v, d, boot, args.gamma, args.lam)
                obs += o
                acts += a
                logps += lp
                advs.append(adv)
                rets.append(ret)
            segments, n_seg = [], 0
            pg, vf, ent, kl, used, end_kl = ppo_update(model, opt, (obs, acts, logps, np.concatenate(advs),
                                                       np.concatenate(rets)), args)
            update += 1
            wall = time.time() - t_start
            R = np.array(recent) if recent else np.full((1, 5), np.nan)
            row = [update, hops, episodes, wall / 3600, R[:, 0].mean(), R[:, 1].mean(), R[:, 2].mean(),
                   R[:, 3].mean(), R[:, 4].mean(), pg, vf, ent, kl, model.log_std.exp().mean().item(),
                   hops / wall, used, end_kl, *model.log_std.detach().exp().tolist()]
            log.writerow([f"{x:.5g}" if isinstance(x, float) else x for x in row])
            log_f.flush()
            print(f"[{args.name}] upd {update:4d} hops {hops:7d} eps {episodes:6d} {wall / 3600:5.2f} h | "
                  f"return {row[4]:+.2f} success {row[5]:.2f} final {row[6]:.2f} m hops/ep {row[7]:.1f} "
                  f"fail {row[8]:.2f} | kl {kl:.4f} std {row[13]:.2f} | {row[14]:.1f} hops/s", flush=True)
            torch.save(model.state_dict(), os.path.join(out, "policy.pt"))
            video_due = videos is not None and update % args.video_every == 0
            if update % args.save_every == 0 or video_due:
                torch.save(model.state_dict(), os.path.join(out, f"policy_{hops}.pt"))
            if video_due:
                videos.start(f"policy_{hops}.pt")
        if videos:                                # reached the limit: video of the final policy
            videos.wait()
            torch.save(model.state_dict(), os.path.join(out, f"policy_{hops}.pt"))
            if not os.path.exists(os.path.join(out, "videos", f"policy_{hops}.mp4")):
                videos.start(f"policy_{hops}.pt")
                videos.wait()
    except KeyboardInterrupt:
        print("interrupted, saving")
    finally:
        torch.save(model.state_dict(), os.path.join(out, "policy.pt"))
        log_f.close()
        envs.close()
        print(f"[{args.name}] done: {hops} hops, {episodes} episodes, {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
