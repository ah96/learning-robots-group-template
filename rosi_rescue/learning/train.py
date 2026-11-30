"""Train ROSI in the Dojo with PPO (Stable-Baselines3).

    ros2 run rosi_rescue train --config config/l1.yaml --seed 1

What happens:
    1. n_envs Dojos run in parallel and collect experience with the current policy.
    2. Every n_envs * n_steps environment steps, PPO updates the network (n_epochs passes).
    3. Every eval_every steps, the policy is tested on held-out episodes it never trains on,
       and the best model so far is saved.

Output folder runs/<name>_s<seed>/:
    model.zip, best_model.zip   final and best network (best = highest held-out score)
    config.yaml                 the settings, needed to load the model (encoder!)
    eval.csv                    your learning curve on held-out episodes: plot it
    progress.csv                PPO's own diagnostics (entropy, value loss, ...), see the Student Guide
    run_info.json               environment steps and wall-clock time, for the compute budget

Always train at least three seeds (--seed 1, 2, 3) before you believe a result.
"""
import argparse
import csv
import json
import os
import platform
import shutil
import time

import numpy as np
import yaml

import rosi2d_core as r2

from .training_env import build_encoder, make_env


def evaluate_model(model, cfg, n_episodes):
    """Deterministic policy on held-out episodes: success, collision, SPL and score."""
    env = r2.make(cfg["level"], conditions=cfg.get("eval_conditions", cfg.get("conditions", "dojo")),
                  map_set=cfg.get("map_set", "public"), privileged=False, camera=cfg.get("camera", False))
    encoder = build_encoder(cfg)
    rows = []
    for k in range(n_episodes):
        raw, info = env.reset(seed=cfg["eval_seeds"][0] + k)
        encoder.reset()
        done = False
        while not done:
            action, _ = model.predict(encoder(raw), deterministic=True)
            raw, _, term, trunc, info = env.step(action)
            done = term or trunc
        rows.append(info["metrics"])
    s = r2.summarize(rows)
    return {k: s[k]["mean"] for k in ("success_rate", "collision_rate", "spl", "score")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="training seed (overrides the config)")
    ap.add_argument("--steps", type=int, default=None, help="total environment steps (overrides the config)")
    ap.add_argument("--out", default=None, help="output directory (default: runs/<name>_s<seed>)")
    args = ap.parse_args(argv)

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    total = args.steps or cfg["total_steps"]
    run_dir = args.out or os.path.join(cfg.get("out_dir", "runs"), f"{cfg['name']}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)
    cfg.update(seed=seed, total_steps=total, algorithm="PPO")
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # parallel Dojos: subprocesses use several CPU cores (set `subprocess: false` on Windows/macOS if needed)
    n_envs = cfg.get("n_envs", 4)
    vec_cls = SubprocVecEnv if n_envs > 1 and cfg.get("subprocess", True) else DummyVecEnv
    venv = make_vec_env(make_env(cfg, train=True), n_envs=n_envs, seed=seed, vec_env_cls=vec_cls)

    ppo = dict(cfg.get("ppo", {}))
    net = ppo.pop("net_arch", [128, 128])
    if cfg.get("init_from"):
        # warm start (curriculum): continue from an earlier model, e.g. L2 from your L1 policy.
        # The encoder must produce the same input size, or loading fails.
        model = PPO.load(cfg["init_from"], env=venv, device="cpu", seed=seed, **ppo)
        print(f"initialised from {cfg['init_from']}", flush=True)
    else:
        model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, policy_kwargs={"net_arch": net}, **ppo)
    model.set_logger(configure(run_dir, ["csv"]))

    eval_every, eval_eps = cfg.get("eval_every", 50_000), cfg.get("eval_episodes", 50)
    t_start = time.time()

    class Evaluate(BaseCallback):
        """Every eval_every steps: test on held-out episodes, log, keep the best model."""

        def __init__(self):
            super().__init__()
            self.next, self.best = eval_every, -1.0
            self.file = open(os.path.join(run_dir, "eval.csv"), "w", newline="")
            self.csv = csv.writer(self.file)
            self.csv.writerow(["steps", "minutes", "success_rate", "collision_rate", "spl", "score"])

        def _on_step(self):
            if self.num_timesteps >= self.next:
                self.next += eval_every
                m = evaluate_model(self.model, cfg, eval_eps)
                minutes = (time.time() - t_start) / 60
                self.csv.writerow([self.num_timesteps, round(minutes, 2), m["success_rate"], m["collision_rate"],
                                   m["spl"], m["score"]])
                self.file.flush()
                print(f"{self.num_timesteps:>9} steps {minutes:6.1f} min | held-out success {m['success_rate']:.0%} "
                      f"collisions {m['collision_rate']:.0%} SPL {m['spl']:.2f} score {m['score']:.2f}", flush=True)
                if m["score"] > self.best:
                    self.best = m["score"]
                    self.model.save(os.path.join(run_dir, "best_model.zip"))
            return True

    print(f"training {cfg['name']} (seed {seed}) for {total:,} steps with {n_envs} envs -> {run_dir}", flush=True)
    model.learn(total_timesteps=total, callback=Evaluate())
    model.save(os.path.join(run_dir, "model.zip"))
    if not os.path.exists(os.path.join(run_dir, "best_model.zip")):
        shutil.copy(os.path.join(run_dir, "model.zip"), os.path.join(run_dir, "best_model.zip"))
    info = {"env_steps": int(model.num_timesteps), "wall_clock_h": round((time.time() - t_start) / 3600, 3),
            "machine": platform.processor() or platform.machine(), "cpus": os.cpu_count(),
            "numpy": np.__version__, "seed": seed}
    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    venv.close()
    print(f"done: {info['env_steps']:,} steps in {info['wall_clock_h']:.2f} h. Models in {run_dir}")


if __name__ == "__main__":
    main()
