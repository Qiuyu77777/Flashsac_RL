"""Run the historical A+C + KL + p_both experiment with its recorded Hydra overrides."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "experiments" / "p_both"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def overrides(seed):
    cfg = read(f"seed{seed}.json")
    return [f"{k}={v}" for k, v in cfg.items()]


def verify():
    """Offline archive integrity checks. No environment creation or GPU access."""
    sources = read("source_sha256.json")
    for path, expected in sources.items():
        raw = (ROOT / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch: {path}. Check for line ending conversion.")
    summary = read("results.json")
    with (DATA / "evaluations.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    finals = []
    for seed in range(3):
        cfg = read(f"seed{seed}.json")
        expected = {
            "seed": str(seed), "env.env_name": "HalfCheetah-v4", "num_env_steps": "1000000",
            "num_eval_episodes": "50", "agent.enable_fresh_stale_mixing": "true",
            "agent.enable_age_weighted_sampling": "true", "agent.age_decay_beta": "0.2",
            "agent.fresh_data_ratio": "0.3", "agent.actor_opt_method": "kl",
            "agent.actor_opt_kl_threshold": "0.05", "agent.precision_control": "true",
            "agent.early_fixed": "false", "agent.early_start": "30000",
            "agent.early_lr_end": "650000", "agent.early_entropy_end": "300000",
        }
        if any(cfg.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Invalid training settings for seed {seed}")
        records = [r for r in rows if int(r["seed"]) == seed]
        steps = [int(r["env_steps"]) for r in records]
        returns = [float(r["avg_return"]) for r in records]
        if steps != list(range(0, 1000001, 100000)) + [1000000] or not all(map(math.isfinite, returns)):
            raise ValueError(f"Incomplete evaluation history for seed {seed}")
        item = summary["runs"][seed]
        late = statistics.mean([returns[-4], returns[-3], returns[-1]])
        if (item["seed"] != seed or item["final"] != returns[-1]
                or not math.isclose(late, item["late_mean"])):
            raise ValueError(f"Unexpected evaluation summary for seed {seed}")
        finals.append(returns[-1])
    if not (math.isclose(statistics.mean(finals), summary["mean"])
            and math.isclose(statistics.stdev(finals), summary["sample_std"])):
        raise ValueError("Three-seed statistics disagree with the archived evaluations")
    print(f"Verified {len(sources)} source files and three seeds. "
          f"Recorded return {statistics.mean(finals):.2f} +/- {statistics.stdev(finals):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", choices=["0", "1", "2", "all"], help="Train one seed or all three sequentially")
    mode.add_argument("--check", action="store_true", help="Check the archive without training")
    args = parser.parse_args()
    if args.check:
        verify()
        return
    seeds = range(3) if args.seed == "all" else [int(args.seed)]
    for seed in seeds:
        cmd = [sys.executable, "-u", "train.py"]
        for override in overrides(seed):
            cmd.extend(["--overrides", override])
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        print(f"Starting A+C + original KL + p_both, seed {seed}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
