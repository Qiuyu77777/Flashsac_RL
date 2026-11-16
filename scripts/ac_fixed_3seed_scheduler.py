#!/usr/bin/env python3
"""Unattended 3-seed × {Baseline, A-only, A+C fixed} scheduler for FlashSAC.

Safety:
  - Never kill foreign processes, never GPU reset / reboot.
  - Never use GPUs showing ERR! / unreadable util.
  - Prefer empty GPUs; if AC_SCHED_ALLOW_COLOCATE=1 (default), also launch onto
    a busy GPU when free VRAM >= AC_SCHED_MIN_FREE_MIB (FlashSAC is small).
  - Chain launch (default on): after OUR job completes 1M, immediately start the
    next pending on the SAME gpu_id — closes inter-job snatch window.
  - Never overwrite completed reusable runs; never resume incomplete ckpts.
  - On CUDA/crash/stale logs: mark failed / auto-requeue; keep artifacts.

State dir: runs/sched_ac_fixed_1m/_scheduler/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
GROUP_NEW = "sched_ac_fixed_1m"
GROUP_REUSED = "sched_ac_delay_1m"
STATE_DIR = ROOT / "runs" / GROUP_NEW / "_scheduler"
STATE_PATH = STATE_DIR / "queue_state.json"
SCHED_LOG = STATE_DIR / "scheduler.log"
PID_PATH = STATE_DIR / "scheduler.pid"

# Formal protocol (verified against scripts/run_ac_seeds_100k.sh + seed0 metas).
NUM_ENV_STEPS = 1_000_000
EVAL_POINTS = (100_000, 300_000, 500_000, 700_000, 1_000_000)

DEFAULT_POLL_SEC = int(os.environ.get("AC_SCHED_POLL_SEC", "60"))
DEFAULT_MAX_WAIT_SEC = int(os.environ.get("AC_SCHED_MAX_WAIT_SEC", str(14 * 24 * 3600)))
DEFAULT_STALE_SEC = int(os.environ.get("AC_SCHED_STALE_SEC", str(45 * 60)))
# Heartbeat grace after launch (env create / buffer fill).
DEFAULT_STARTUP_GRACE_SEC = int(os.environ.get("AC_SCHED_STARTUP_GRACE_SEC", str(20 * 60)))
# Auto-requeue incomplete/interrupted jobs (preempt, reboot, SIGTERM/KILL, stale).
MAX_INTERRUPT_REQUEUES = int(os.environ.get("AC_SCHED_MAX_INTERRUPT_REQUEUES", "5"))
# User override: allow nvidia-smi ERR!/util-N/A GPUs if torch CUDA probe still passes.
ALLOW_UNHEALTHY_IF_PROBE_OK = os.environ.get("AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK", "0") in {
    "1",
    "true",
    "True",
    "YES",
    "yes",
}
# After a successful complete, immediately launch next pending on the same GPU
# (skip idle wait). Default ON — closes inter-job snatch window.
CHAIN_LAUNCH = os.environ.get("AC_SCHED_CHAIN_LAUNCH", "1") in {
    "1",
    "true",
    "True",
    "YES",
    "yes",
}
# Brief pause so our finished process releases CUDA before the next Popen.
CHAIN_SETTLE_SEC = float(os.environ.get("AC_SCHED_CHAIN_SETTLE_SEC", "2"))
# Co-locate on GPUs that already have foreign compute if free VRAM is enough.
ALLOW_COLOCATE = os.environ.get("AC_SCHED_ALLOW_COLOCATE", "1") in {
    "1",
    "true",
    "True",
    "YES",
    "yes",
}
# Conservative headroom for FlashSAC HalfCheetah (models+EGL); buffer is on CPU.
MIN_FREE_MIB = float(os.environ.get("AC_SCHED_MIN_FREE_MIB", "6000"))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{utc_now()}] {msg}"
    print(line, flush=True)
    with SCHED_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


@dataclass
class Job:
    job_id: str
    arm: str  # baseline | a_only | ac_fixed
    seed: int
    exp_name: str
    group_name: str
    status: str  # pending | running | complete | failed | needs_review | reused_complete
    reused: bool = False
    cmd: list[str] = field(default_factory=list)
    gpu_id: Optional[int] = None
    pid: Optional[int] = None
    log_path: Optional[str] = None
    tb_path: Optional[str] = None
    model_ckpt: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    wall_sec: Optional[float] = None
    exit_code: Optional[int] = None
    final_step: Optional[int] = None
    final_return: Optional[float] = None
    returns_at: dict[str, float] = field(default_factory=dict)
    git_head: Optional[str] = None
    error: Optional[str] = None
    notes: str = ""
    interrupt_requeues: int = 0  # auto-requeue count after preempt/crash/incomplete


@dataclass
class QueueState:
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    paused: bool = False
    pause_reason: str = ""
    git_head: str = ""
    jobs: list[Job] = field(default_factory=list)
    poll_sec: int = DEFAULT_POLL_SEC
    max_wait_sec: int = DEFAULT_MAX_WAIT_SEC
    stale_sec: int = DEFAULT_STALE_SEC
    startup_grace_sec: int = DEFAULT_STARTUP_GRACE_SEC
    wait_started_at: Optional[str] = None


def git_head() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        )
    except Exception:
        return "NA"


def save_state(state: QueueState) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.updated_at = utc_now()
    tmp = STATE_PATH.with_suffix(".tmp")
    payload = asdict(state)
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE_PATH)


def load_state() -> Optional[QueueState]:
    if not STATE_PATH.exists():
        return None
    raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    jobs = [Job(**j) for j in raw.get("jobs", [])]
    raw["jobs"] = jobs
    return QueueState(**{k: v for k, v in raw.items() if k in QueueState.__dataclass_fields__})


def common_overrides(seed: int, group: str, exp: str) -> list[str]:
    """Shared formal overrides (matched to successful seed0 / run_ac_seeds_100k)."""
    pairs = [
        ("group_name", group),
        ("exp_name", exp),
        ("seed", str(seed)),
        ("env", "mujoco"),
        ("env.env_name", "HalfCheetah-v4"),
        ("num_env_steps", str(NUM_ENV_STEPS)),
        ("num_train_envs", "1"),
        ("num_eval_envs", "1"),
        ("num_record_envs", "1"),
        ("num_eval_episodes", "50"),
        ("num_record_episodes", "1"),
        ("agent", "flashSAC"),
        ("agent.buffer_max_length", "1_000_000"),
        ("agent.buffer_min_length", "10_000"),
        ("agent.buffer_device_type", "cpu"),
        ("agent.sample_batch_size", "512"),
        ("agent.use_amp", "false"),
        ("agent.use_compile", "false"),
        ("updates_per_interaction_step", "1"),
        ("agent.asymmetric_observation", "false"),
        ("gamma", "0.99"),
        ("n_step", "1"),
        ("agent.enable_latent_predictor", "false"),
        ("agent.enable_latent_constraint", "false"),
        ("agent.fresh_data_ratio", "0.3"),
        ("agent.fresh_data_window", "10000"),
        ("agent.partition_fallback", "fill_from_other"),
        ("agent.age_decay_mode", "exponential"),
        ("agent.age_scale", "100000"),
        ("agent.age_decay_beta", "0.2"),
        ("agent.uniform_mix", "0.1"),
        ("agent_load_path", "null"),
        ("buffer_load_path", "null"),
    ]
    out: list[str] = []
    for k, v in pairs:
        out.extend(["--overrides", f"{k}={v}"])
    return out


def arm_overrides(arm: str) -> list[str]:
    if arm == "baseline":
        return [
            "--overrides",
            "agent.enable_fresh_stale_mixing=false",
            "--overrides",
            "agent.enable_age_weighted_sampling=false",
        ]
    if arm == "a_only":
        return [
            "--overrides",
            "agent.enable_fresh_stale_mixing=true",
            "--overrides",
            "agent.enable_age_weighted_sampling=false",
        ]
    if arm == "ac_fixed":
        # Fixed A+C: C on from step 0. Do NOT append +age_decay_enable_after_*
        # (Hydra defaults / FlashSACConfig defaults keep enable_after=0).
        return [
            "--overrides",
            "agent.enable_fresh_stale_mixing=true",
            "--overrides",
            "agent.enable_age_weighted_sampling=true",
            "--overrides",
            "agent.age_decay_beta=0.2",
        ]
    raise ValueError(arm)


def build_cmd(arm: str, seed: int, group: str, exp: str) -> list[str]:
    return (
        ["uv", "run", "python", "train.py"]
        + common_overrides(seed, group, exp)
        + arm_overrides(arm)
    )


def read_tb(run_dir: Path) -> dict[str, Any]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:
        return {"ok": False, "why": f"tb_import:{e}"}
    ev = list(run_dir.rglob("events.out.tfevents*"))
    if not ev:
        return {"ok": False, "why": "no_events"}
    ea = EventAccumulator(str(ev[0].parent), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if "avg_return" not in tags:
        return {"ok": False, "why": "no_avg_return", "tb": str(ev[0].parent)}
    sc = ea.Scalars("avg_return")
    curve = {int(s.step): float(s.value) for s in sc}
    last = sc[-1]
    at = {}
    for p in EVAL_POINTS:
        if p in curve:
            at[str(p)] = curve[p]
        else:
            # nearest within 1k
            near = min(curve.keys(), key=lambda x: abs(x - p)) if curve else None
            if near is not None and abs(near - p) <= 1000:
                at[str(p)] = curve[near]
    return {
        "ok": True,
        "tb": str(ev[0].parent),
        "final_step": int(last.step),
        "final_return": float(last.value),
        "n_eval": len(sc),
        "returns_at": at,
        "curve": [(int(s.step), float(s.value)) for s in sc],
    }


def find_latest_run_dir(group: str, exp: str) -> Optional[Path]:
    root = ROOT / "runs" / group / exp
    if not root.exists():
        return None
    cands = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def find_step1m_ckpt(group: str, exp: str) -> Optional[Path]:
    root = ROOT / "models" / group / exp
    if not root.exists():
        return None
    hits = list(root.rglob("step1000000/agent_state.pt"))
    return hits[0] if hits else None


def log_shows_success(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    text = log_path.read_bytes().replace(b"\r", b"\n").decode("utf-8", "replace")
    return ("Successfully saved checkpoint" in text) and ("1000000/1000000" in text)


def verify_complete_run(group: str, exp: str, log_glob: Optional[str] = None) -> dict[str, Any]:
    """Strict completeness: TB final step>=1M, step1000000 ckpt, success log line."""
    run = find_latest_run_dir(group, exp)
    if run is None:
        return {"ok": False, "why": "missing_run_dir"}
    tb = read_tb(run)
    if not tb.get("ok"):
        return {"ok": False, "why": tb.get("why"), "run": str(run)}
    if int(tb["final_step"]) < NUM_ENV_STEPS:
        return {
            "ok": False,
            "why": f"final_step={tb['final_step']}<{NUM_ENV_STEPS}",
            "run": str(run),
            **tb,
        }
    ckpt = find_step1m_ckpt(group, exp)
    if ckpt is None:
        return {"ok": False, "why": "missing_step1000000_ckpt", "run": str(run), **tb}
    log_ok = False
    log_path = None
    candidates: list[Path] = []
    # Absolute log path from a live job (Path.glob rejects non-relative patterns).
    if log_glob:
        p = Path(log_glob)
        if p.is_absolute():
            if p.exists():
                candidates.append(p)
        else:
            candidates.extend(ROOT.glob(log_glob))
    candidates.extend(ROOT.glob(f"logs/{exp}_*.log"))
    # Dedup while preferring newer mtimes first.
    uniq: list[Path] = []
    seen: set[str] = set()
    for h in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        key = str(h.resolve()) if h.exists() else str(h)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(h)
    for h in uniq:
        if log_shows_success(h):
            log_ok = True
            log_path = h
            break
    if not log_ok:
        return {
            "ok": False,
            "why": "log_missing_success_marker",
            "run": str(run),
            "ckpt": str(ckpt),
            **tb,
        }
    return {
        "ok": True,
        "run": str(run),
        "ckpt": str(ckpt),
        "log": str(log_path),
        **tb,
    }


def nvidia_smi_raw() -> tuple[bool, str]:
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
        return True, out
    except Exception as e:
        return False, str(e)


def list_gpus() -> list[dict[str, Any]]:
    """Return per-GPU health + compute PIDs."""
    ok, raw = nvidia_smi_raw()
    if not ok:
        return []
    # Parse ERR! lines associated with GPU index blocks is fragile; use query + text.
    try:
        q = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception:
        return []

    gpus: list[dict[str, Any]] = []
    for line in q.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        util_s, mem_used_s, mem_total_s = parts[2], parts[3], parts[4]
        mem_free_s = parts[5] if len(parts) > 5 else ""
        util_bad = util_s in {"[N/A]", "N/A", ""}
        # nvidia-smi text marks broken GPUs with ERR!; query util becomes N/A.
        err = util_bad and ("ERR!" in raw)
        healthy = (not err) and (not util_bad)
        try:
            mem_used_v = float(mem_used_s)
        except ValueError:
            mem_used_v = -1.0
        try:
            mem_total_v = float(mem_total_s)
        except ValueError:
            mem_total_v = -1.0
        try:
            mem_free_v = float(mem_free_s)
        except ValueError:
            mem_free_v = (mem_total_v - mem_used_v) if mem_total_v >= 0 and mem_used_v >= 0 else -1.0
        gpus.append(
            {
                "index": idx,
                "uuid": parts[1],
                "util": util_s,
                "mem_used": mem_used_v,
                "mem_total": mem_total_v,
                "mem_free": mem_free_v,
                "healthy": healthy,
                "err": err or util_bad,
                "compute_pids": [],
            }
        )

    # compute apps
    try:
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception:
        apps = ""
    uuid_to_idx = {g["uuid"]: g["index"] for g in gpus}
    for line in apps.strip().splitlines():
        if not line.strip() or "[N/A]" in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        uuid, pid_s, name = parts[0], parts[1], parts[2]
        if pid_s == "[N/A]":
            continue
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        idx = uuid_to_idx.get(uuid)
        if idx is None:
            continue
        for g in gpus:
            if g["index"] == idx:
                cmdline = ""
                try:
                    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
                except Exception:
                    cmdline = ""
                g["compute_pids"].append(
                    {"pid": pid, "name": name, "cmdline": cmdline}
                )
    return gpus


def is_our_train_cmd(cmdline: str) -> bool:
    return ("train.py" in cmdline) and (
        GROUP_NEW in cmdline or f"group_name={GROUP_NEW}" in cmdline or f"group_name={GROUP_REUSED}" in cmdline
    )


def _probe_env_for_gpu(gpu_id: int) -> dict[str, str]:
    """Env for child probes. CVD remaps the chosen GPU to local index 0."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "egl")
    # Critical: after CVD remapping, EGL must target local device 0 — NOT physical gpu_id.
    env["MUJOCO_EGL_DEVICE_ID"] = "0"
    ld = env.get("LD_LIBRARY_PATH", "")
    mj = str(Path.home() / ".mujoco/mujoco210/bin")
    if mj not in ld:
        env["LD_LIBRARY_PATH"] = f"{mj}:{ld}" if ld else mj
    return env


def probe_torch_cuda(gpu_id: int) -> tuple[bool, str]:
    """Require real CUDA alloc under CUDA_VISIBLE_DEVICES=gpu_id (subprocess)."""
    code = (
        "import os,torch\n"
        "ok=torch.cuda.is_available() and torch.cuda.device_count()>=1\n"
        "if not ok:\n"
        "  print('PROBE_FAIL no_cuda'); raise SystemExit(2)\n"
        "x=torch.zeros(8,device='cuda'); torch.cuda.synchronize()\n"
        "print('PROBE_OK', torch.cuda.get_device_name(0))\n"
    )
    try:
        out = subprocess.check_output(
            [str(ROOT / ".venv/bin/python"), "-c", code],
            env=_probe_env_for_gpu(gpu_id),
            text=True,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        if "PROBE_OK" in out:
            return True, out.strip().splitlines()[-1]
        return False, out.strip()[:200]
    except subprocess.CalledProcessError as e:
        return False, (e.output or str(e))[:200]
    except Exception as e:
        return False, str(e)[:200]


def probe_mujoco_egl(gpu_id: int) -> tuple[bool, str]:
    """Require HalfCheetah gym.make(rgb_array)+reset under EGL (catches GPU ERR hangs)."""
    code = (
        "import gymnasium as gym\n"
        "env=gym.make('HalfCheetah-v4', render_mode='rgb_array')\n"
        "env.reset(seed=0); env.close()\n"
        "print('EGL_PROBE_OK')\n"
    )
    try:
        out = subprocess.check_output(
            [str(ROOT / ".venv/bin/python"), "-c", code],
            env=_probe_env_for_gpu(gpu_id),
            text=True,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        if "EGL_PROBE_OK" in out:
            return True, "EGL_PROBE_OK"
        return False, out.strip()[:200]
    except subprocess.TimeoutExpired:
        return False, "EGL_PROBE_TIMEOUT"
    except subprocess.CalledProcessError as e:
        return False, (e.output or str(e))[:200]
    except Exception as e:
        return False, str(e)[:200]


def probe_gpu_ready(gpu_id: int) -> tuple[bool, str]:
    """Torch CUDA + MuJoCo EGL probes for a specific physical GPU id."""
    ok, detail = probe_torch_cuda(gpu_id)
    if not ok:
        return False, f"TORCH_PROBE_FAIL({detail})"
    ok_e, detail_e = probe_mujoco_egl(gpu_id)
    if not ok_e:
        return False, f"EGL_PROBE_FAIL({detail_e})"
    return True, f"{detail}|{detail_e}"


def select_idle_gpu(gpus: list[dict[str, Any]]) -> tuple[Optional[int], str]:
    """Pick a GPU that passes torch CUDA + MuJoCo EGL probes.

    Policy:
      - Prefer healthy exclusive-idle GPUs (no compute apps).
      - If AC_SCHED_ALLOW_COLOCATE=1: also accept busy GPUs with
        mem_free >= AC_SCHED_MIN_FREE_MIB (skip if our own train already there).
      - Unknown PID without cmdline => pause reason returned to caller.
      - AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK=1: degraded ERR! GPUs if probes OK.

    Note: chain launch bypasses this and uses probe_gpu_ready on a held GPU.
    """
    if not gpus:
        return None, "nvidia-smi_failed_or_empty"
    reasons: list[str] = []

    def _occupancy(g: dict[str, Any]) -> tuple[str, str]:
        """Return (mode, detail) where mode in exclusive|colocate|blocked."""
        idx = g["index"]
        procs = g.get("compute_pids") or []
        free = float(g.get("mem_free") or -1)
        if not procs:
            return "exclusive", f"free={free:.0f}MiB"
        for p in procs:
            cmd = p.get("cmdline") or ""
            if not cmd:
                return "blocked", f"gpu{idx}_unknown_process_pid_{p['pid']}_no_cmdline"
            if is_our_train_cmd(cmd):
                names = ",".join(
                    f"{x['pid']}:{(x.get('cmdline') or x.get('name') or '')[:40]}" for x in procs
                )
                return "blocked", f"gpu{idx}=OUR_TRAIN_ALREADY({names})"
        names = ",".join(
            f"{p['pid']}:{(p.get('cmdline') or p.get('name') or '')[:40]}" for p in procs
        )
        if ALLOW_COLOCATE and free >= MIN_FREE_MIB:
            return "colocate", f"free={free:.0f}MiB>=min={MIN_FREE_MIB:.0f};others={names}"
        if ALLOW_COLOCATE:
            return "blocked", f"gpu{idx}=LOW_FREE({free:.0f}MiB<{MIN_FREE_MIB:.0f};{names})"
        return "blocked", f"gpu{idx}=BUSY({names})"

    def _try_candidate(
        g: dict[str, Any], *, degraded: bool, allow_colocate: bool
    ) -> tuple[Optional[int], str]:
        idx = g["index"]
        mode, detail = _occupancy(g)
        if mode == "blocked":
            if "unknown_process" in detail:
                return None, detail
            reasons.append(detail if detail.startswith("gpu") else f"gpu{idx}={detail}")
            return None, ""
        if mode == "colocate" and not allow_colocate:
            reasons.append(f"gpu{idx}=BUSY_SKIP_COLOCATE_PASS({detail})")
            return None, ""
        ok, pdetail = probe_torch_cuda(idx)
        if not ok:
            tag = "UNHEALTHY+TORCH_FAIL" if degraded else "TORCH_PROBE_FAIL"
            reasons.append(f"gpu{idx}={tag}({pdetail})")
            return None, ""
        ok_e, detail_e = probe_mujoco_egl(idx)
        if not ok_e:
            tag = "UNHEALTHY+EGL_FAIL" if degraded else "EGL_PROBE_FAIL"
            reasons.append(f"gpu{idx}={tag}({detail_e})")
            return None, ""
        if mode == "colocate":
            tag = "colocate_degraded_probes_ok" if degraded else "colocate_probes_ok"
        else:
            tag = "idle_degraded_probes_ok" if degraded else "idle_healthy_probes_ok"
        return idx, f"{tag}:{detail}|{pdetail}|{detail_e}"

    def _pass(*, degraded: bool, allow_colocate: bool) -> tuple[Optional[int], str]:
        for g in gpus:
            idx = g["index"]
            if degraded:
                if not (g.get("err") or not g.get("healthy")):
                    continue
            else:
                if g.get("err") or not g.get("healthy"):
                    reasons.append(f"gpu{idx}=UNHEALTHY(util={g.get('util')})")
                    continue
            picked, why = _try_candidate(g, degraded=degraded, allow_colocate=allow_colocate)
            if why.startswith("gpu") and "unknown_process" in why:
                return None, why
            if picked is not None:
                return picked, why
        return None, ""

    # Pass 1: healthy exclusive idle
    picked, why = _pass(degraded=False, allow_colocate=False)
    if why.startswith("gpu") and "unknown_process" in why:
        return None, why
    if picked is not None:
        return picked, why

    # Pass 2: healthy colocate if enabled
    if ALLOW_COLOCATE:
        picked, why = _pass(degraded=False, allow_colocate=True)
        if why.startswith("gpu") and "unknown_process" in why:
            return None, why
        if picked is not None:
            return picked, why

    # Pass 3/4: degraded ERR! GPUs
    if ALLOW_UNHEALTHY_IF_PROBE_OK:
        picked, why = _pass(degraded=True, allow_colocate=False)
        if why.startswith("gpu") and "unknown_process" in why:
            return None, why
        if picked is not None:
            return picked, why
        if ALLOW_COLOCATE:
            picked, why = _pass(degraded=True, allow_colocate=True)
            if why.startswith("gpu") and "unknown_process" in why:
                return None, why
            if picked is not None:
                return picked, why
    return None, "; ".join(reasons)


def init_queue(force: bool = False) -> QueueState:
    existing = load_state()
    if existing and not force:
        log("Loaded existing queue_state.json (use --reinit to rebuild pending only carefully)")
        return existing

    gh = git_head()
    jobs: list[Job] = []

    # Reuse verified seed0 baseline / a_only
    for arm, exp, expected_ret in [
        ("baseline", "baseline_seed0", 14829.0),
        ("a_only", "a_only_seed0", 14705.0),
    ]:
        ver = verify_complete_run(GROUP_REUSED, exp)
        if not ver.get("ok"):
            raise RuntimeError(f"Cannot reuse {exp}: {ver}")
        # Sanity on reported return (within 5)
        if abs(float(ver["final_return"]) - expected_ret) > 5.0:
            log(
                f"WARN {exp} final_return={ver['final_return']} vs expected~{expected_ret} (still complete)"
            )
        jobs.append(
            Job(
                job_id=f"{arm}_seed0",
                arm=arm,
                seed=0,
                exp_name=exp,
                group_name=GROUP_REUSED,
                status="reused_complete",
                reused=True,
                tb_path=ver.get("tb"),
                model_ckpt=ver.get("ckpt"),
                log_path=ver.get("log"),
                final_step=ver.get("final_step"),
                final_return=ver.get("final_return"),
                returns_at=ver.get("returns_at") or {},
                git_head=gh,
                notes=f"reused from {GROUP_REUSED}; verified 1M+ckpt+log",
                ended_at=utc_now(),
            )
        )

    # Pending matrix jobs
    pending_specs = [
        ("ac_fixed", 0, "ac_fixed_beta02_seed0"),
        ("baseline", 1, "baseline_seed1"),
        ("a_only", 1, "a_only_seed1"),
        ("ac_fixed", 1, "ac_fixed_beta02_seed1"),
        ("baseline", 2, "baseline_seed2"),
        ("a_only", 2, "a_only_seed2"),
        ("ac_fixed", 2, "ac_fixed_beta02_seed2"),
    ]
    for arm, seed, exp in pending_specs:
        # Never treat failed seed1 dirs as complete
        cmd = build_cmd(arm, seed, GROUP_NEW, exp)
        jobs.append(
            Job(
                job_id=f"{arm}_seed{seed}",
                arm=arm,
                seed=seed,
                exp_name=exp,
                group_name=GROUP_NEW,
                status="pending",
                reused=False,
                cmd=cmd,
                git_head=gh,
            )
        )

    state = QueueState(
        created_at=utc_now(),
        updated_at=utc_now(),
        git_head=gh,
        jobs=jobs,
        poll_sec=DEFAULT_POLL_SEC,
        max_wait_sec=DEFAULT_MAX_WAIT_SEC,
        stale_sec=DEFAULT_STALE_SEC,
        startup_grace_sec=DEFAULT_STARTUP_GRACE_SEC,
        wait_started_at=utc_now(),
    )
    save_state(state)
    return state


def write_job_meta(job: Job, extra: dict[str, Any] | None = None) -> None:
    d = STATE_DIR / "jobs" / job.job_id
    d.mkdir(parents=True, exist_ok=True)
    meta = asdict(job)
    if extra:
        meta.update(extra)
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def launch_job(job: Job, gpu_id: int) -> tuple[Job, subprocess.Popen, Any]:
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"{job.exp_name}_{ts}.log"
    meta_dir = ROOT / "runs" / job.group_name / job.exp_name / "_launch_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "run_meta.txt").write_text(
        "\n".join(
            [
                f"exp={job.exp_name}",
                f"seed={job.seed}",
                f"arm={job.arm}",
                f"group={job.group_name}",
                f"timestamp_utc={utc_now()}",
                f"git_head={git_head()}",
                f"cuda_visible={gpu_id}",
                f"scheduler=ac_fixed_3seed_scheduler",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("TMPDIR", "/data/jhy2/tmp")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/data/jhy2/.torch_cache")
    env.setdefault("MUJOCO_GL", "egl")
    # CVD remaps selected GPU -> local 0; EGL id must match remapped index.
    env["MUJOCO_EGL_DEVICE_ID"] = "0"
    env.setdefault("MKL_SERVICE_FORCE_INTEL", "0")
    ld = env.get("LD_LIBRARY_PATH", "")
    mj = str(Path.home() / ".mujoco/mujoco210/bin")
    if mj not in ld:
        env["LD_LIBRARY_PATH"] = f"{mj}:{ld}" if ld else mj

    cmd = job.cmd or build_cmd(job.arm, job.seed, job.group_name, job.exp_name)
    log(f"LAUNCH {job.job_id} on GPU{gpu_id}: {' '.join(cmd)}")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    # Best-effort: slightly prefer our train vs opportunistic CPU contention (needs rights).
    try:
        os.setpriority(os.PRIO_PROCESS, proc.pid, -5)
    except Exception:
        pass
    job.status = "running"
    job.gpu_id = gpu_id
    job.pid = proc.pid
    job.log_path = str(log_path)
    job.started_at = utc_now()
    job.cmd = cmd
    job.git_head = git_head()
    write_job_meta(job, {"cmdline": cmd})
    return job, proc, log_f


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_interrupt_like(exit_code: Optional[int], error: Optional[str]) -> bool:
    """True for preempt/reboot/signal/incomplete — safe to auto-requeue from scratch."""
    err = (error or "").lower()
    if any(
        k in err
        for k in (
            "incomplete",
            "stale",
            "missing_run",
            "final_step",
            "log_missing",
            "preempt",
            "interrupted",
            "running_pid_dead",
            "cuda_or_accel",
            "exit_143",
            "exit_137",
            "exit_130",
            "exit_-9",
            "exit_-15",
        )
    ):
        return True
    if exit_code in {None, 130, 137, 143, -9, -15}:
        return True
    # Non-zero exit without a verified 1M completion is treated as interrupt/crash.
    if exit_code not in {None, 0}:
        return True
    return False


def auto_requeue_interrupt(state: QueueState, job: Job, reason: str) -> bool:
    """Reset job to pending for a fresh 1M run. Returns False if retry budget exhausted."""
    n = int(getattr(job, "interrupt_requeues", 0) or 0)
    if n >= MAX_INTERRUPT_REQUEUES:
        job.status = "needs_review"
        job.error = f"max_interrupt_requeues_{n}:{reason}"
        state.paused = True
        state.pause_reason = f"{job.job_id}:{job.error}"
        log(
            f"NEEDS_REVIEW {job.job_id}: exceeded {MAX_INTERRUPT_REQUEUES} interrupt requeues "
            f"({reason}) — PAUSED"
        )
        write_job_meta(job)
        return False
    job.interrupt_requeues = n + 1
    job.status = "pending"
    job.error = reason
    job.pid = None
    job.gpu_id = None
    job.started_at = None
    job.ended_at = utc_now()
    job.exit_code = None
    job.final_step = None
    job.final_return = None
    job.returns_at = {}
    job.model_ckpt = None
    job.tb_path = None
    job.wall_sec = None
    # Never resume incomplete ckpt — launch always uses agent_load_path=null.
    job.notes = (
        job.notes + f"; auto_requeue_interrupt#{job.interrupt_requeues}:{reason}@{utc_now()}"
    ).strip("; ")
    state.paused = False
    state.pause_reason = ""
    state.wait_started_at = utc_now()
    log(
        f"AUTO-REQUEUE {job.job_id} -> pending "
        f"(attempt {job.interrupt_requeues}/{MAX_INTERRUPT_REQUEUES}): {reason}"
    )
    write_job_meta(job)
    return True


def recover_running_job(state: QueueState) -> Optional[Job]:
    """On scheduler restart: reattach live PIDs; complete or auto-requeue dead ones."""
    for j in state.jobs:
        if j.status != "running":
            continue
        if pid_alive(j.pid):
            log(f"REATTACH running {j.job_id} pid={j.pid} — will monitor until exit")
            return j
        # PID dead but still marked running
        ver = verify_complete_run(j.group_name, j.exp_name, log_glob=j.log_path)
        if ver.get("ok"):
            j.status = "complete"
            j.final_step = ver.get("final_step")
            j.final_return = ver.get("final_return")
            j.returns_at = ver.get("returns_at") or {}
            j.model_ckpt = ver.get("ckpt")
            j.tb_path = ver.get("tb")
            j.ended_at = j.ended_at or utc_now()
            j.notes = (j.notes + "; recovered_complete_after_scheduler_restart").strip("; ")
            log(f"RECOVERED complete {j.job_id}")
            write_job_meta(j)
            continue
        reason = f"running_pid_dead_incomplete:{ver.get('why')}"
        auto_requeue_interrupt(state, j, reason)
        # Continue scanning other running jobs; none left to reattach.
        continue
    return None


def monitor_until_done(
    state: QueueState, job: Job, proc: subprocess.Popen, log_f
) -> Job:
    assert job.log_path
    log_path = Path(job.log_path)
    last_progress = time.time()
    last_size = log_path.stat().st_size if log_path.exists() else 0
    t0 = time.time()
    while True:
        rc = proc.poll()
        now = time.time()
        if log_path.exists():
            sz = log_path.stat().st_size
            mtime = log_path.stat().st_mtime
            if sz > last_size or (now - mtime) < 5:
                last_progress = now
                last_size = max(last_size, sz)
            # Also detect tqdm step advancement
            try:
                chunk = log_path.read_bytes()[-8000:].replace(b"\r", b"\n").decode("utf-8", "replace")
                if re.search(r"\d+/1000000", chunk):
                    last_progress = now
            except Exception:
                pass

        age = now - last_progress
        grace = state.startup_grace_sec if (now - t0) < state.startup_grace_sec else 0
        stale_limit = state.stale_sec + grace
        if rc is None and age > stale_limit:
            err = f"stale_log_no_progress_{int(age)}s"
            job.ended_at = utc_now()
            job.wall_sec = now - t0
            log(f"STALE {job.job_id}: {err} — terminating OUR train child, then auto-requeue")
            # Foreign processes are never killed; only our training process group.
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            job.exit_code = proc.poll()
            auto_requeue_interrupt(state, job, err)
            break

        if rc is not None:
            job.exit_code = rc
            job.ended_at = utc_now()
            job.wall_sec = now - t0
            log_f.flush()
            # Verify outcome
            ver = verify_complete_run(job.group_name, job.exp_name, log_glob=str(log_path))
            run_dir = find_latest_run_dir(job.group_name, job.exp_name)
            if run_dir:
                job.tb_path = str(run_dir)
            if ver.get("ok") and rc == 0:
                job.status = "complete"
                job.final_step = ver.get("final_step")
                job.final_return = ver.get("final_return")
                job.returns_at = ver.get("returns_at") or {}
                job.model_ckpt = ver.get("ckpt")
                job.tb_path = ver.get("tb") or job.tb_path
                log(f"COMPLETE {job.job_id} return={job.final_return} wall={job.wall_sec:.0f}s")
            else:
                err = ver.get("why") or f"exit_{rc}"
                try:
                    txt = log_path.read_bytes().replace(b"\r", b"\n").decode("utf-8", "replace")
                    if "CUDA" in txt or "AcceleratorError" in txt:
                        err = f"cuda_or_accel:{err}"
                except Exception:
                    pass
                if ver.get("final_step"):
                    job.final_step = ver.get("final_step")
                if ver.get("final_return") is not None:
                    job.final_return = ver.get("final_return")
                if is_interrupt_like(rc, err):
                    auto_requeue_interrupt(state, job, err)
                else:
                    job.status = "failed"
                    job.error = err
                    state.paused = True
                    state.pause_reason = f"{job.job_id}:{err}"
                    log(f"FAILED {job.job_id}: {err} — queue PAUSED")
            break
        time.sleep(30)
    try:
        log_f.close()
    except Exception:
        pass
    write_job_meta(job)
    return job


def all_matrix_done(state: QueueState) -> bool:
    """9 slots: baseline/a_only/ac_fixed × seeds 0..2 all complete or reused_complete."""
    need = {(a, s) for a in ("baseline", "a_only", "ac_fixed") for s in (0, 1, 2)}
    have = set()
    for j in state.jobs:
        if j.status in {"complete", "reused_complete"} and (j.arm, j.seed) in need:
            have.add((j.arm, j.seed))
    return have == need


def generate_report(state: QueueState) -> tuple[Path, Path]:
    out_dir = ROOT / "runs" / GROUP_NEW / "_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"ac_fixed_3seed_summary_{ts}.csv"
    md_path = out_dir / f"ac_fixed_3seed_summary_{ts}.md"

    # Index jobs
    by = {(j.arm, j.seed): j for j in state.jobs if j.status in {"complete", "reused_complete"}}
    rows = []
    for seed in (0, 1, 2):
        for arm in ("baseline", "a_only", "ac_fixed"):
            j = by.get((arm, seed))
            if not j:
                continue
            row = {
                "seed": seed,
                "arm": arm,
                "exp_name": j.exp_name,
                "group": j.group_name,
                "final_return": j.final_return,
                "final_step": j.final_step,
                "wall_sec": j.wall_sec,
                "gpu_id": j.gpu_id,
                "status": j.status,
                "tb_path": j.tb_path,
                "log_path": j.log_path,
            }
            for p in EVAL_POINTS:
                row[f"ret_{p}"] = (j.returns_at or {}).get(str(p))
            rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["seed"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    import math

    def mean_std(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        m = sum(vals) / len(vals)
        if len(vals) < 2:
            return m, 0.0
        var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
        return m, math.sqrt(var)

    lines = []
    lines.append("# FlashSAC A+C fixed 3-seed summary\n")
    lines.append(f"Generated: {utc_now()}\n")
    lines.append(f"Git: `{state.git_head}`\n")
    lines.append("\n## Per-seed finals\n")
    lines.append("| seed | Baseline | A-only | A+C fixed | A-only−Base | A+C−Base | A+C−A-only |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for seed in (0, 1, 2):
        b = by.get(("baseline", seed))
        a = by.get(("a_only", seed))
        c = by.get(("ac_fixed", seed))
        if not (b and a and c):
            lines.append(f"| {seed} | incomplete | | | | | |")
            continue
        br, ar, cr = b.final_return, a.final_return, c.final_return
        assert br is not None and ar is not None and cr is not None
        lines.append(
            f"| {seed} | {br:.1f} | {ar:.1f} | {cr:.1f} | {ar-br:.1f} | {cr-br:.1f} | {cr-ar:.1f} |"
        )

    lines.append("\n## 3-seed mean ± std (final return)\n")
    for arm, label in [("baseline", "Baseline"), ("a_only", "A-only"), ("ac_fixed", "A+C fixed")]:
        vals = [by[(arm, s)].final_return for s in (0, 1, 2) if (arm, s) in by and by[(arm, s)].final_return is not None]
        m, sd = mean_std([float(v) for v in vals if v is not None])
        lines.append(f"- **{label}**: n={len(vals)} mean={m:.1f} ± {sd:.1f}\n")

    lines.append("\n## Curve points (avg_return)\n")
    for p in EVAL_POINTS:
        lines.append(f"\n### step={p}\n")
        lines.append("| seed | Baseline | A-only | A+C fixed |\n|---:|---:|---:|---:|\n")
        for seed in (0, 1, 2):
            cells = []
            for arm in ("baseline", "a_only", "ac_fixed"):
                j = by.get((arm, seed))
                v = (j.returns_at or {}).get(str(p)) if j else None
                cells.append(f"{v:.1f}" if v is not None else "NA")
            lines.append(f"| {seed} | " + " | ".join(cells) + " |\n")

    lines.append("\n## Wall time\n")
    lines.append("| seed | arm | wall_sec | hours |\n|---:|---|---:|---:|\n")
    for seed in (0, 1, 2):
        for arm in ("baseline", "a_only", "ac_fixed"):
            j = by.get((arm, seed))
            if not j:
                continue
            ws = j.wall_sec
            if ws is None:
                lines.append(f"| {seed} | {arm} | NA (reused) | NA |\n")
            else:
                lines.append(f"| {seed} | {arm} | {ws:.0f} | {ws/3600:.2f} |\n")

    lines.append(
        "\n> Only verified complete runs included. Delayed A+C variant is **not** in this matrix.\n"
    )
    md_path.write_text("".join(lines), encoding="utf-8")
    # also write latest symlinks
    (out_dir / "latest.csv").write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "latest.md").write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    log(f"Wrote report {md_path}")
    return csv_path, md_path


def next_pending(state: QueueState) -> Optional[Job]:
    for j in state.jobs:
        if j.status == "pending":
            return j
    return None


def status_text(state: QueueState) -> str:
    lines = [
        f"paused={state.paused} reason={state.pause_reason!r}",
        f"git={state.git_head}",
        f"updated={state.updated_at}",
    ]
    for j in state.jobs:
        lines.append(
            f"  {j.job_id:22s} {j.status:16s} seed={j.seed} ret={j.final_return} gpu={j.gpu_id} err={j.error}"
        )
    return "\n".join(lines)


def cmd_dry_run() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state = init_queue(force=True)
    ok_smi, raw = nvidia_smi_raw()
    gpus = list_gpus() if ok_smi else []
    log("=== DRY-RUN ===")
    log(status_text(state))
    log(f"nvidia-smi_ok={ok_smi}")
    for g in gpus:
        log(
            f"GPU{g['index']}: healthy={g['healthy']} err={g['err']} util={g['util']} "
            f"mem={g['mem_used']} pids={[(p['pid'], (p.get('cmdline') or '')[:50]) for p in g['compute_pids']]}"
        )
    gpu, why = select_idle_gpu(gpus) if gpus else (None, "no_gpus")
    log(f"selected_gpu={gpu} reason={why}")
    for j in state.jobs:
        if j.status == "pending":
            cmd = j.cmd or build_cmd(j.arm, j.seed, j.group_name, j.exp_name)
            log(f"PENDING {j.job_id}: {' '.join(cmd)}")
    print(status_text(state))
    return 0


def cmd_run() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    state = load_state() or init_queue(force=True)
    # Honor current env (queue_state may have stale poll_sec from older runs).
    state.poll_sec = DEFAULT_POLL_SEC
    save_state(state)
    log(f"Scheduler start pid={os.getpid()}")
    log(
        f"chain_launch={CHAIN_LAUNCH} settle_sec={CHAIN_SETTLE_SEC} "
        f"colocate={ALLOW_COLOCATE} min_free_mib={MIN_FREE_MIB} poll_sec={state.poll_sec}"
    )
    log(status_text(state))

    # After OUR successful complete, prefer this GPU for the next pending (no idle wait).
    chain_gpu: Optional[int] = None

    # Re-attach / triage running jobs from prior scheduler crash
    reattach = recover_running_job(state)
    save_state(state)
    if state.paused:
        log(f"Paused during recover: {state.pause_reason}")
    elif reattach is not None and reattach.pid and pid_alive(reattach.pid):
        # Monitor existing PID via polling exit (no Popen handle)
        log(f"Monitoring existing pid={reattach.pid} for {reattach.job_id}")
        class _Proc:
            def __init__(self, pid: int):
                self.pid = pid
            def poll(self):
                return None if pid_alive(self.pid) else 0
            def terminate(self):
                try:
                    os.kill(self.pid, signal.SIGTERM)
                except OSError:
                    pass
            def wait(self, timeout=None):
                t0 = time.time()
                while pid_alive(self.pid):
                    if timeout and time.time() - t0 > timeout:
                        raise TimeoutError()
                    time.sleep(1)
        log_f = open(reattach.log_path or os.devnull, "a", encoding="utf-8")
        # monkey: monitor uses killpg — wrap
        proc = _Proc(reattach.pid)
        # Use a thin adapter for killpg path
        orig_monitor = monitor_until_done

        def _mon(state, job, proc, log_f):
            # simplified wait for reattached
            assert job.log_path
            log_path = Path(job.log_path)
            last_progress = time.time()
            t0 = time.time()
            while pid_alive(job.pid):
                now = time.time()
                if log_path.exists() and (now - log_path.stat().st_mtime) < 10:
                    last_progress = now
                if now - last_progress > state.stale_sec + state.startup_grace_sec:
                    try:
                        os.kill(job.pid, signal.SIGTERM)  # type: ignore[arg-type]
                    except OSError:
                        pass
                    auto_requeue_interrupt(state, job, "stale_during_reattach")
                    break
                time.sleep(30)
            else:
                ver = verify_complete_run(job.group_name, job.exp_name, log_glob=job.log_path)
                job.ended_at = utc_now()
                job.wall_sec = time.time() - t0
                if ver.get("ok"):
                    job.status = "complete"
                    job.final_step = ver.get("final_step")
                    job.final_return = ver.get("final_return")
                    job.returns_at = ver.get("returns_at") or {}
                    job.model_ckpt = ver.get("ckpt")
                    job.exit_code = 0
                    write_job_meta(job)
                else:
                    auto_requeue_interrupt(
                        state, job, f"reattach_exit_incomplete:{ver.get('why')}"
                    )
            try:
                log_f.close()
            except Exception:
                pass
            return job

        job2 = _mon(state, reattach, proc, log_f)
        for i, j in enumerate(state.jobs):
            if j.job_id == job2.job_id:
                state.jobs[i] = job2
                break
        save_state(state)
        if (
            CHAIN_LAUNCH
            and job2.status == "complete"
            and job2.gpu_id is not None
        ):
            chain_gpu = int(job2.gpu_id)
            log(f"CHAIN arm: keep GPU{chain_gpu} for next pending after reattach complete")

    while True:
        state = load_state() or state
        if state.paused:
            chain_gpu = None
            log(f"PAUSED: {state.pause_reason} (run: ctl resume after manual fix; failed jobs not auto-retried)")
            time.sleep(state.poll_sec)
            continue

        if all_matrix_done(state):
            log("All 9 matrix jobs complete — generating report")
            generate_report(state)
            save_state(state)
            return 0

        job = next_pending(state)
        if job is None:
            chain_gpu = None
            log("No pending jobs but matrix incomplete — pausing")
            state.paused = True
            state.pause_reason = "no_pending_but_incomplete"
            save_state(state)
            time.sleep(state.poll_sec)
            continue

        gpu: Optional[int] = None
        why = ""

        # Chain: hold the GPU we just finished on — do not require idle.
        if chain_gpu is not None and CHAIN_LAUNCH:
            cand = chain_gpu
            chain_gpu = None
            if CHAIN_SETTLE_SEC > 0:
                time.sleep(CHAIN_SETTLE_SEC)
            ok_probe, detail = probe_gpu_ready(cand)
            if ok_probe:
                gpu, why = cand, f"chain_hold:{detail}"
                log(
                    f"CHAIN hold GPU{cand} → next={job.job_id} "
                    f"(skip idle wait; settle={CHAIN_SETTLE_SEC}s)"
                )
            else:
                log(f"CHAIN probe failed GPU{cand}: {detail} — fall back to idle wait")

        if gpu is None:
            ok_smi, raw = nvidia_smi_raw()
            if not ok_smi:
                log(f"nvidia-smi failed: {raw[:200]} — wait")
                time.sleep(state.poll_sec)
                continue

            gpus = list_gpus()
            gpu, why = select_idle_gpu(gpus)
            if gpu is None:
                if "unknown_process" in why:
                    state.paused = True
                    state.pause_reason = why
                    save_state(state)
                    log(f"PAUSE safety: {why}")
                    continue
                if state.wait_started_at:
                    try:
                        t0 = datetime.strptime(state.wait_started_at, "%Y-%m-%dT%H:%M:%SZ").replace(
                            tzinfo=timezone.utc
                        )
                        waited = (datetime.now(timezone.utc) - t0).total_seconds()
                        if waited > state.max_wait_sec:
                            state.paused = True
                            state.pause_reason = f"max_wait_exceeded:{why}"
                            save_state(state)
                            log(state.pause_reason)
                            return 2
                    except Exception:
                        pass
                log(f"Waiting for idle healthy GPU: {why}")
                time.sleep(state.poll_sec)
                continue

        state.wait_started_at = utc_now()
        if why.startswith("chain_hold"):
            log(f"LAUNCH (chain) {job.job_id} on GPU{gpu}: {why}")
        job2, proc, log_f = launch_job(job, gpu)
        for i, j in enumerate(state.jobs):
            if j.job_id == job.job_id:
                state.jobs[i] = job2
                break
        save_state(state)
        job2 = monitor_until_done(state, job2, proc, log_f)
        for i, j in enumerate(state.jobs):
            if j.job_id == job2.job_id:
                state.jobs[i] = job2
                break
        save_state(state)
        if state.paused:
            chain_gpu = None
            continue
        if (
            CHAIN_LAUNCH
            and job2.status == "complete"
            and job2.gpu_id is not None
            and next_pending(state) is not None
        ):
            chain_gpu = int(job2.gpu_id)
            log(f"CHAIN arm: keep GPU{chain_gpu} for next pending after {job2.job_id}")
        else:
            chain_gpu = None

    return 0


def cmd_status() -> int:
    state = load_state()
    if not state:
        print("No queue_state.json — run dry-run/init first")
        return 1
    print(status_text(state))
    print(f"state_file={STATE_PATH}")
    print(f"sched_log={SCHED_LOG}")
    if PID_PATH.exists():
        print(f"scheduler_pid_file={PID_PATH.read_text().strip()}")
    gpus = list_gpus()
    for g in gpus:
        print(
            f"GPU{g['index']}: healthy={g['healthy']} util={g['util']} "
            f"n_compute={len(g['compute_pids'])}"
        )
    return 0


def cmd_pause() -> int:
    state = load_state()
    if not state:
        return 1
    state.paused = True
    state.pause_reason = "manual_pause"
    save_state(state)
    log("Manual pause")
    return 0


def cmd_resume() -> int:
    state = load_state()
    if not state:
        return 1
    # Do not auto-retry failed jobs
    state.paused = False
    state.pause_reason = ""
    state.wait_started_at = utc_now()
    save_state(state)
    log("Manual resume (failed jobs stay failed; only pending will run)")
    return 0


def cmd_requeue(job_id: str) -> int:
    """Manually move failed/needs_review -> pending (never auto)."""
    state = load_state()
    if not state:
        return 1
    found = False
    for j in state.jobs:
        if j.job_id == job_id:
            if j.status not in {"failed", "needs_review"}:
                print(f"{job_id} status={j.status} — only failed/needs_review can requeue")
                return 2
            j.status = "pending"
            j.error = None
            j.pid = None
            j.gpu_id = None
            j.started_at = None
            j.ended_at = None
            j.exit_code = None
            j.notes = (j.notes + f"; requeued_at={utc_now()}").strip("; ")
            found = True
            write_job_meta(j)
            break
    if not found:
        print(f"unknown job_id={job_id}")
        return 1
    state.paused = False
    state.pause_reason = ""
    state.wait_started_at = utc_now()
    save_state(state)
    log(f"Requeued {job_id} -> pending; pause cleared")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=["dry-run", "init", "run", "status", "pause", "resume", "report", "requeue"],
    )
    ap.add_argument("--reinit", action="store_true", help="Rebuild queue (destructive to state file)")
    ap.add_argument("--job", default="", help="job_id for requeue")
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.command == "dry-run":
        return cmd_dry_run()
    if args.command == "init":
        init_queue(force=args.reinit or not STATE_PATH.exists())
        print(status_text(load_state()))  # type: ignore
        return 0
    if args.command == "run":
        if not STATE_PATH.exists():
            init_queue(force=True)
        return cmd_run()
    if args.command == "status":
        return cmd_status()
    if args.command == "pause":
        return cmd_pause()
    if args.command == "resume":
        return cmd_resume()
    if args.command == "report":
        state = load_state()
        if not state:
            return 1
        if not all_matrix_done(state):
            print("Matrix incomplete; writing partial report anyway")
        generate_report(state)
        return 0
    if args.command == "requeue":
        if not args.job:
            print("--job JOB_ID required")
            return 1
        return cmd_requeue(args.job)
    return 1


if __name__ == "__main__":
    sys.exit(main())
