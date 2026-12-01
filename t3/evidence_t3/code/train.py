#!/usr/bin/env python3
"""PPO для ходьбы Go1 на CPU. Запуск: python3 train.py [--smoke] [--resume run/ckpt_last.pt]"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

from go1_env import vec_worker
from obs_utils import ACT_DIM, OBS_DIM

DEFAULT_SCENE = os.path.expanduser("~/go1-simulator-public/models/mujoco/unitree_go1/scene.xml")


class VecEnv:
    def __init__(self, scene, n_workers, envs_per_worker, seed):
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=vec_worker, args=(child, scene, envs_per_worker, seed + 1000 * w, {}), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        self.n = n_workers * envs_per_worker
        self.per = envs_per_worker

    def reset(self):
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i * self.per:(i + 1) * self.per]))
        res = [c.recv() for c in self.conns]
        obs, rew, term, trunc, fin = (np.concatenate([r[k] for r in res]) for k in range(5))
        infos = [x for r in res for x in r[5]]
        return obs, rew, term, trunc, fin, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass


class RunningMeanStd:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


def main():
    import torch
    import torch.nn as nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=DEFAULT_SCENE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs-per-worker", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.workers, args.envs_per_worker, args.horizon, args.iters = 2, 2, 16, 3

    out = args.out or os.path.join("runs", time.strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else ""))
    os.makedirs(out, exist_ok=True)
    cfg = dict(vars(args), gamma=0.99, lam=0.95, clip=0.2, epochs=5, minibatches=4, desired_kl=0.01,
               ent_coef=0.005, hidden=[256, 128, 64], init_std=0.7)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)

    vec = VecEnv(args.scene, args.workers, args.envs_per_worker, args.seed)   # до работы с torch
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def mlp(out_dim, gain):
        layers, d = [], OBS_DIM
        for h in cfg["hidden"]:
            lin = nn.Linear(d, h)
            nn.init.orthogonal_(lin.weight, math.sqrt(2))
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.ELU()]
            d = h
        lin = nn.Linear(d, out_dim)
        nn.init.orthogonal_(lin.weight, gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        return nn.Sequential(*layers)

    actor, critic = mlp(ACT_DIM, 0.01), mlp(1, 1.0)
    log_std = nn.Parameter(torch.full((ACT_DIM,), math.log(cfg["init_std"])))
    params = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    lr = 3e-4
    opt = torch.optim.Adam(params, lr=lr)
    norm = RunningMeanStd(OBS_DIM)
    it0, total_steps = 0, 0

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        log_std.data = ck["log_std"]
        opt.load_state_dict(ck["opt"])
        norm.mean, norm.var, norm.count = ck["norm"]
        it0, total_steps, lr = ck["it"] + 1, ck["steps"], ck["lr"]

    def export_npz(path):
        lins = [m for m in actor if isinstance(m, nn.Linear)]
        data = dict(obs_mean=norm.mean, obs_var=norm.var, n_layers=len(lins))
        for i, l in enumerate(lins):
            data[f"W{i}"] = l.weight.detach().numpy()
            data[f"b{i}"] = l.bias.detach().numpy()
        np.savez(path, **data)

    def save(it, tag):
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.data,
                        opt=opt.state_dict(), norm=(norm.mean, norm.var, norm.count), it=it,
                        steps=total_steps, lr=lr), os.path.join(out, f"ckpt_{tag}.pt"))
        export_npz(os.path.join(out, f"policy_{tag}.npz"))

    logf = open(os.path.join(out, "log.csv"), "a", newline="")
    log = csv.writer(logf)
    if it0 == 0:
        log.writerow(["iter", "steps", "mean_return", "mean_len", "episodes", "lr", "std", "kl", "seconds"])

    T, N = args.horizon, vec.n
    obs = vec.reset()
    gamma, lam = cfg["gamma"], cfg["lam"]
    try:
        for it in range(it0, args.iters):
            t_start = time.time()
            ob_raw = np.zeros((T, N, OBS_DIM), np.float32)
            ob = np.zeros((T, N, OBS_DIM), np.float32)
            ac = np.zeros((T, N, ACT_DIM), np.float32)
            mu_b = np.zeros((T, N, ACT_DIM), np.float32)
            lp = np.zeros((T, N), np.float32)
            val = np.zeros((T, N), np.float32)
            rew = np.zeros((T, N), np.float32)
            done = np.zeros((T, N), np.float32)
            ep_info = []
            std = torch.exp(log_std)
            for t in range(T):
                on = norm.normalize(obs)
                with torch.no_grad():
                    ot = torch.from_numpy(on)
                    mu = actor(ot)
                    act = mu + std * torch.randn_like(mu)
                    logp = (-0.5 * ((act - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)
                    v = critic(ot).squeeze(-1)
                obs_n, r, term, trunc, fin, infos = vec.step(act.numpy())
                idx = np.where(trunc)[0]
                if len(idx):
                    with torch.no_grad():
                        vf = critic(torch.from_numpy(norm.normalize(fin[idx]))).squeeze(-1).numpy()
                    r = r.copy()
                    r[idx] += gamma * vf
                ob_raw[t], ob[t], ac[t], mu_b[t], lp[t], val[t] = obs, on, act.numpy(), mu.numpy(), logp.numpy(), v.numpy()
                rew[t], done[t] = r, (term | trunc).astype(np.float32)
                ep_info += infos
                obs = obs_n
            with torch.no_grad():
                last_v = critic(torch.from_numpy(norm.normalize(obs))).squeeze(-1).numpy()
            adv = np.zeros((T, N), np.float32)
            gae = np.zeros(N, np.float32)
            for t in reversed(range(T)):
                nxt = last_v if t == T - 1 else val[t + 1]
                nt = 1.0 - done[t]
                delta = rew[t] + gamma * nxt * nt - val[t]
                gae = delta + gamma * lam * nt * gae
                adv[t] = gae
            ret = adv + val
            norm.update(ob_raw.reshape(-1, OBS_DIM))
            total_steps += T * N

            B = T * N
            f_ob, f_ac = torch.from_numpy(ob.reshape(B, -1)), torch.from_numpy(ac.reshape(B, -1))
            f_mu, f_lp = torch.from_numpy(mu_b.reshape(B, -1)), torch.from_numpy(lp.reshape(B))
            f_adv, f_ret = torch.from_numpy(adv.reshape(B)), torch.from_numpy(ret.reshape(B))
            old_std = torch.exp(log_std).detach()
            kl_mean = 0.0
            for _ in range(cfg["epochs"]):
                perm = torch.randperm(B)
                for mb in perm.chunk(cfg["minibatches"]):
                    mu = actor(f_ob[mb])
                    s = torch.exp(log_std)
                    logp = (-0.5 * ((f_ac[mb] - mu) / s) ** 2 - torch.log(s) - 0.5 * math.log(2 * math.pi)).sum(-1)
                    ratio = torch.exp(logp - f_lp[mb])
                    a = f_adv[mb]
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
                    vloss = ((critic(f_ob[mb]).squeeze(-1) - f_ret[mb]) ** 2).mean()
                    ent = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
                    loss = pg + 1.0 * vloss - cfg["ent_coef"] * ent
                    with torch.no_grad():
                        kl = (torch.log(s / old_std) + (old_std ** 2 + (f_mu[mb] - mu) ** 2) / (2 * s ** 2) - 0.5).sum(-1).mean()
                        kl_mean = float(kl)
                        if kl_mean > cfg["desired_kl"] * 2:
                            lr = max(1e-5, lr / 1.5)
                        elif 0 < kl_mean < cfg["desired_kl"] / 2:
                            lr = min(1e-2, lr * 1.5)
                        for g in opt.param_groups:
                            g["lr"] = lr
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

            mret = float(np.mean([e[0] for e in ep_info])) if ep_info else float("nan")
            mlen = float(np.mean([e[1] for e in ep_info])) if ep_info else float("nan")
            dt = time.time() - t_start
            log.writerow([it, total_steps, mret, mlen, len(ep_info), lr, float(torch.exp(log_std).detach().mean()), kl_mean, dt])
            logf.flush()
            print(f"it {it:5d} | steps {total_steps / 1e6:7.2f}M | return {mret:8.2f} | len {mlen:6.1f} | "
                  f"eps {len(ep_info):3d} | lr {lr:.1e} | std {float(torch.exp(log_std).detach().mean()):.2f} | {dt:.1f}s", flush=True)
            if it % 25 == 0 or it == args.iters - 1:
                save(it, "last")
            if it % 200 == 0 and it > 0:
                save(it, f"it{it}")
    except KeyboardInterrupt:
        print("прервано, сохраняю")
    finally:
        save(it if "it" in dir() else 0, "last")
        vec.close()
        logf.close()


if __name__ == "__main__":
    main()
