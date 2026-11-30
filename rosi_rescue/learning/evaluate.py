"""Evaluate a trained model in the Dojo on held-out episodes, and record GIFs.

    ros2 run rosi_rescue evaluate --model runs/l1_s1/best_model.zip --episodes 100
    ros2 run rosi_rescue evaluate --model runs/l1_s1/best_model.zip --conditions field --gif gifs/

Quick feedback while you work: watch the GIFs, they show in seconds what a
learning curve hides. The numbers in your report must come from the referee in
the Field (`ros2 launch rosi2d_arena referee.launch.py`), not from this script.
"""
import argparse
import json
import os

import rosi2d_core as r2

from .policy import Policy, load_config


def run_episodes(policy, level, conditions, map_set, seeds, camera=False):
    """Play one episode per seed with `policy` and return the referee-style metrics per episode."""
    env = r2.make(level, conditions=conditions, map_set=map_set, privileged=False, camera=camera)
    rows = []
    for seed in seeds:
        raw, info = env.reset(seed=int(seed))
        policy.reset()
        done = False
        while not done:
            raw, _, term, trunc, info = env.step(policy(raw))
            done = term or trunc
        rows.append(info["metrics"])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", help="default: the level the model was trained on")
    ap.add_argument("--conditions", default="dojo", help="dojo | field | randomized | cup")
    ap.add_argument("--map-set", default="public")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=90_000, help="held-out public seeds: 90000-99999")
    ap.add_argument("--gif", help="directory: also record the first 3 episodes as GIFs")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the best guess")
    args = ap.parse_args(argv)

    level = args.level or load_config(args.model)["level"]
    policy = Policy(args.model, deterministic=not args.stochastic)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    rows = run_episodes(policy, level, args.conditions, args.map_set, seeds, camera=policy.camera)
    summary = r2.summarize(rows)
    print(json.dumps({k: summary[k] for k in ("episodes", "success_rate", "collision_rate", "timeout_rate",
                                              "spl", "score")}, indent=2))
    if args.gif:
        os.makedirs(args.gif, exist_ok=True)
        env = r2.make(level, conditions=args.conditions, map_set=args.map_set, render_mode="rgb_array",
                      camera=policy.camera)
        for seed in list(seeds)[:3]:
            policy.reset()
            info = r2.record_gif(env, policy, os.path.join(args.gif, f"{level}_seed{seed}.gif"), seed=seed)
            print(f"gif: seed {seed} -> {info['outcome']}")


if __name__ == "__main__":
    main()
