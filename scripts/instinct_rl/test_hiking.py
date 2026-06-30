"""Hiking in the Wild — Evaluation Script.

This script performs large-scale parallel rollout evaluation of trained parkour
policies on diverse rough terrains, computing the following metrics aligned with
the paper *"Hiking in the Wild: A Scalable Perceptive Parkour Framework for Humanoids"*:

1. **Success Rate (SR)**       — per-terrain-type goal-reaching rate
2. **Mean Landing Area %**      — volume-points-based foot placement quality
3. **Hit Rate**                 — fraction of envs that reached target *or* progressed well
4. **Episode Termination Breakdown** — fall vs timeout vs out-of-bounds

Success = robot reaches at least --required_waypoints distinct commanded target positions
(pos_command_w resampled from terrain flat patches by PoseVelocityCommand).
A waypoint is counted each time the command system assigns a new target.
Fall terminations (base_contact, bad_orientation, root_height) always count as failure.

# 1. Baseline 评估
python scripts/instinct_rl/test_hiking.py \
    --headless \
    --task=Instinct-Parkour-Target-Amp-H1-19DoF-v0 \
    --num_envs=1024 --num_steps=10000 \
    --load_run=/home/zxn/humanoid/Instinct/InstinctLab/logs/instinct_rl/h1_parkour/20260605_103828_baseline_v2_offical_motion_resume_from20260604_184153 \
    --checkpoint=model_24000.pt \
    --required_waypoints=1 \
    --terrain_filter=pyramid_stairs,pyramid_stairs_inv \
    --output_json=/home/zxn/humanoid/Instinct/InstinctLab/logs/instinct_rl/h1_parkour/20260605_103828_baseline_v2_offical_motion_resume_from20260604_184153/test/eval_baseline.json
 

# 2. Foothold 评估（你现在训练的模型）
python scripts/instinct_rl/test_hiking.py \
    --headless \
    --task=Instinct-Parkour-Target-Amp-H1-19DoF-v0 \
    --num_envs=1024 --num_steps=10000 \
    --load_run=/home/zxn/humanoid/Instinct/InstinctLab/logs/instinct_rl/h1_parkour/20260607_161951_foothold_continuous_w0.05_resume_from20260605_171517 \
    --checkpoint=model_34000.pt \
    --required_waypoints=1 \
    --terrain_filter=pyramid_stairs,pyramid_stairs_inv \
    --output_json=/home/zxn/humanoid/Instinct/InstinctLab/logs/instinct_rl/h1_parkour/20260607_161951_foothold_continuous_w0.05_resume_from20260605_171517/test/eval_foothold.json
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

sys.path.append(os.path.join(os.getcwd(), "scripts", "instinct_rl"))

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

# ── CLI Arguments ────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Evaluate parkour policy on diverse terrains.")
parser.add_argument("--video", action="store_true", default=False,
                    help="Record failure-case videos.")
parser.add_argument("--video_dir", type=str, default="eval_videos",
                    help="Directory to save failure-case videos.")
parser.add_argument("--disable_fabric", action="store_true", default=False,
                    help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=1024,
                    help="Number of parallel environments (paper: 1000+).")
parser.add_argument("--num_steps", type=int, default=10000,
                    help="Number of evaluation steps (paper: 10,000).")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--debug", action="store_true", default=False,
                    help="Enable debug mode.")
parser.add_argument("--sample", action="store_true", default=False,
                    help="Sample actions (stochastic policy) instead of deterministic.")
parser.add_argument("--seed", type=int, default=42,
                    help="Random seed for reproducibility.")
parser.add_argument("--required_waypoints", type=int, default=1,
                    help="Minimum number of distinct waypoints (pos_command_w resamples) that must be "
                         "reached for an episode to count as success. Default 1.")
parser.add_argument("--terrain_filter", type=str, default=None,
                    help="Comma-separated terrain types to include (e.g. 'pyramid_stairs,pyramid_stairs_inv'). "
                         "If not set, all terrain types are evaluated. "
                         "NOTE: modifies env_cfg BEFORE gym.make() so only selected terrains are generated.")
parser.add_argument("--stair_height_max", type=float, default=None,
                    help="Override max stair step height (m) for pyramid_stairs and pyramid_stairs_inv. "
                         "Applied BEFORE gym.make(). E.g. --stair_height_max=0.15 for easier stairs.")
# A/B comparison mode
parser.add_argument("--compare_baseline", type=str, default=None,
                    help="Path to baseline checkpoint for A/B comparison.")
parser.add_argument("--compare_ours", type=str, default=None,
                    help="Path to 'ours' checkpoint for A/B comparison.")
parser.add_argument("--baseline_checkpoint", type=str, default="model_19000.pt",
                    help="Baseline checkpoint filename.")
parser.add_argument("--ours_checkpoint", type=str, default="model_19000.pt",
                    help="Ours checkpoint filename.")
parser.add_argument("--baseline_label", type=str, default="Baseline",
                    help="Label for baseline in comparison table.")
parser.add_argument("--ours_label", type=str, default="Baseline + foothold",
                    help="Label for 'ours' in comparison table.")
# Output
parser.add_argument("--output_json", type=str, default=None,
                    help="Path to save evaluation results as JSON.")
parser.add_argument("--no_wandb", action="store_true", default=False,
                    help="Disable wandb logging even if logger=wandb.")

# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym

from instinct_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

from instinctlab.managers.reward_manager import MultiRewardManager
from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

# Import evaluation utilities (same directory)
from test_hiking_utils import (
    TERRAIN_CLASSIFICATION,
    aggregate_across_seeds,
    analyze_failure_cases,
    classify_terrain,
    generate_latex_table,
    is_ascent_terrain,
    is_descent_terrain,
    print_summary_report,
)

# ---------------------------------------------------------------------------
#  Helper: Set random seeds
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ---------------------------------------------------------------------------
#  Data Structures
# ---------------------------------------------------------------------------
@dataclass
class EnvTracker:
    """Tracks per-environment episode state across resets.

    Key metric: num_waypoints_reached — counts how many times PoseVelocityCommand
    assigned a new pos_command_w during the episode.  Each new target = the robot
    progressed past the previous one (either reached it or timed out on it).
    """
    num_envs: int
    device: torch.device = field(default=None, repr=False)  # type: ignore

    # Per-env accumulators (initialized in __post_init__)
    episode_start_step: torch.Tensor = field(init=False, repr=False)
    termination_reason: list[list[str]] = field(init=False, repr=False)
    prev_pos_command_w: torch.Tensor = field(init=False, repr=False)      # (N, 3) previous target for change detection
    num_waypoints_reached: torch.Tensor = field(init=False, repr=False)   # (N,) targets actually reached (dist <= 0.4m)
    min_dist_to_target: torch.Tensor = field(init=False, repr=False)      # (N,) min dist to CURRENT target
    accumulated_safe_ratio_sum: torch.Tensor = field(init=False, repr=False)
    accumulated_steps: torch.Tensor = field(init=False, repr=False)

    # Terrain type per env (assigned at init; updated on reset for curriculum safety)
    terrain_type_per_env: list[str] = field(default_factory=list)

    # Episode history across resets (appended on each reset)
    ep_terrain_types: list[str] = field(default_factory=list, repr=False)
    ep_num_waypoints: list[int] = field(default_factory=list, repr=False)
    ep_terminations: list[str] = field(default_factory=list, repr=False)
    ep_landing_areas: list[float] = field(default_factory=list, repr=False)
    ep_is_success: list[bool] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.device is None:
            raise ValueError("device must be provided")
        self.episode_start_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.termination_reason = [[] for _ in range(self.num_envs)]
        self.prev_pos_command_w = torch.full((self.num_envs, 3), float("inf"), device=self.device)
        self.num_waypoints_reached = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.min_dist_to_target = torch.full((self.num_envs,), float("inf"), device=self.device)
        self.accumulated_safe_ratio_sum = torch.zeros(self.num_envs, device=self.device)
        self.accumulated_steps = torch.zeros(self.num_envs, device=self.device)

    @staticmethod
    def _get_terrain_names_for_envs(env, terrain_type_names: list[str]) -> list[str]:
        """Map each env to its current sub-terrain name using column→name mapping."""
        terrain_importer = env.unwrapped.scene.terrain
        if not (hasattr(terrain_importer, "terrain_types") and len(terrain_type_names) > 0):
            return ["plane"] * env.unwrapped.num_envs
        terrain_cols = terrain_importer.terrain_types.cpu().tolist()
        terrain_cfg = terrain_importer.cfg.terrain_generator
        if terrain_cfg is not None and hasattr(terrain_cfg, "sub_terrains"):
            sub_cfgs = list(terrain_cfg.sub_terrains.values())
            proportions = np.array([c.proportion for c in sub_cfgs])
            proportions /= proportions.sum()
            cumsum = np.cumsum(proportions)
            num_cols = terrain_cfg.num_cols
            sub_indices = [int(np.min(np.where(idx / num_cols + 0.001 < cumsum)[0])) for idx in range(num_cols)]
            sub_names = list(terrain_cfg.sub_terrains.keys())
            return [sub_names[sub_indices[col]] if col < len(sub_indices) else "unknown" for col in terrain_cols]
        return [terrain_type_names[col] if col < len(terrain_type_names) else "unknown" for col in terrain_cols]

    @staticmethod
    def create(env, terrain_type_names: list[str]) -> "EnvTracker":
        """Factory: create tracker with terrain types from terrain generator config."""
        terrain_per_env = EnvTracker._get_terrain_names_for_envs(env, terrain_type_names)
        return EnvTracker(
            num_envs=env.unwrapped.num_envs,
            device=env.unwrapped.device,
            terrain_type_per_env=terrain_per_env,
        )

    def refresh_terrain_labels(self, env, terrain_type_names: list[str]):
        """Re-read terrain assignments (e.g. after curriculum changes levels).
        Called at episode reset so stats are attributed to the correct terrain."""
        self.terrain_type_per_env = self._get_terrain_names_for_envs(env, terrain_type_names)


# ---------------------------------------------------------------------------
#  Metrics Computation
# ---------------------------------------------------------------------------
def compute_success_rate(
    ep_terminations: list[str],
    ep_is_success: list[bool],
    ep_terrain_types: list[str],
    terrain_type_names: list[str],
) -> dict:
    """Compute per-terrain-type Success Rate and overall SR.

    Success = robot reached at least --required_waypoints distinct commanded
    targets (pos_command_w resamples from PoseVelocityCommand, one per 8-12s)
    AND did NOT trigger a fall (base_contact, bad_orientation, root_height).

    time_out and evaluation_truncated are NOT considered failures.

    Returns dict:
        "overall/success_rate", "overall/fall_rate", "overall/timeout_rate"
        "terrain/{name}/success_rate", etc.
    """
    results = {"overall": {"total_episodes": 0, "success": 0, "fall": 0, "timeout": 0, "out_of_bounds": 0}}

    per_terrain: dict[str, dict] = {}
    for tname in terrain_type_names:
        per_terrain[tname] = {"total": 0, "success": 0, "fall": 0, "timeout": 0, "out_of_bounds": 0}

    fall_terms = {"base_contact", "bad_orientation", "root_height"}

    for i in range(len(ep_terminations)):
        term = ep_terminations[i]
        terrain = ep_terrain_types[i] if i < len(ep_terrain_types) else "unknown"
        success = ep_is_success[i] if i < len(ep_is_success) else False

        results["overall"]["total_episodes"] += 1
        per_terrain.setdefault(terrain, {"total": 0, "success": 0, "fall": 0, "timeout": 0, "out_of_bounds": 0})
        per_terrain[terrain]["total"] += 1

        if success:
            results["overall"]["success"] += 1
            per_terrain[terrain]["success"] += 1

        if term in fall_terms:
            results["overall"]["fall"] += 1
            per_terrain[terrain]["fall"] += 1
        elif term == "time_out":
            results["overall"]["timeout"] += 1
            per_terrain[terrain]["timeout"] += 1
        elif term == "terrain_out_bound":
            results["overall"]["out_of_bounds"] += 1
            per_terrain[terrain]["out_of_bounds"] += 1
        elif term == "evaluation_truncated":
            pass  # counted in total_episodes, contributes to denominator only

    # Compute rates
    total = max(results["overall"]["total_episodes"], 1)
    results["overall"]["success_rate"] = results["overall"]["success"] / total
    results["overall"]["fall_rate"] = results["overall"]["fall"] / total
    results["overall"]["timeout_rate"] = results["overall"]["timeout"] / total

    for tname, stats in per_terrain.items():
        t = max(stats["total"], 1)
        stats["success_rate"] = stats["success"] / t
        stats["fall_rate"] = stats["fall"] / t
        stats["timeout_rate"] = stats["timeout"] / t
        results[f"terrain/{tname}"] = stats

    return results


def compute_landing_area_percentage(
    ep_landing_areas: list[float],
    ep_terrain_types: list[str],
    terrain_type_names: list[str],
) -> dict:
    """Compute Mean Landing Area % (safe_ratio) per terrain type.

    Landing Area = fraction of volume points in safe contact (not penetrating edges).
    This uses the safe_ratio already tracked by FootholdStatMonitorTerm.
    Values are typically 0.94–0.99 (paper Table I).

    Returns dict:
        "overall/mean_landing_area", "terrain/{name}/mean_landing_area"
    """
    results = {}
    all_vals = []

    per_terrain_vals: dict[str, list[float]] = defaultdict(list)
    for i, la in enumerate(ep_landing_areas):
        terrain = ep_terrain_types[i] if i < len(ep_terrain_types) else "unknown"
        per_terrain_vals[terrain].append(la)
        all_vals.append(la)

    if all_vals:
        results["overall/mean_landing_area"] = np.mean(all_vals)
        results["overall/std_landing_area"] = np.std(all_vals)

    for tname in terrain_type_names:
        vals = per_terrain_vals.get(tname, [])
        if vals:
            results[f"terrain/{tname}/mean_landing_area"] = np.mean(vals)
            results[f"terrain/{tname}/std_landing_area"] = np.std(vals)
            results[f"terrain/{tname}/count_landing_area"] = len(vals)

    return results


def classify_terrain_for_stairs(terrain_name: str) -> str:
    """Map sub-terrain names to high-level paper categories: Ascent / Descent / Other.

    Uses the shared classification from test_hiking_utils.
    """
    if is_ascent_terrain(terrain_name):
        return "Ascent"
    elif is_descent_terrain(terrain_name):
        return "Descent"
    else:
        return "Other"


def compute_paper_table(
    ep_terminations: list[str],
    ep_is_success: list[bool],
    ep_terrain_types: list[str],
    ep_landing_areas: list[float],
) -> dict:
    """Generate a paper-style Table I / Table II summary.

    Returns a dict suitable for JSON serialization and printing.
    """
    # Classify each episode as Ascent / Descent / Other
    categories = [classify_terrain_for_stairs(t) for t in ep_terrain_types]

    fall_terms = {"base_contact", "bad_orientation", "root_height"}

    stats: dict[str, dict] = {
        "Ascent": {"total": 0, "success": 0, "fall": 0, "landing_sum": 0.0, "landing_count": 0},
        "Descent": {"total": 0, "success": 0, "fall": 0, "landing_sum": 0.0, "landing_count": 0},
        "Other":  {"total": 0, "success": 0, "fall": 0, "landing_sum": 0.0, "landing_count": 0},
    }

    for i in range(len(ep_terminations)):
        cat = categories[i] if i < len(categories) else "Other"
        term = ep_terminations[i]
        success = ep_is_success[i] if i < len(ep_is_success) else False
        la = ep_landing_areas[i] if i < len(ep_landing_areas) else 0.0

        stats[cat]["total"] += 1
        if success:
            stats[cat]["success"] += 1
        if term in fall_terms:
            stats[cat]["fall"] += 1
        if la > 0:
            stats[cat]["landing_sum"] += la
            stats[cat]["landing_count"] += 1

    # Compute rates
    for cat in stats:
        t = max(stats[cat]["total"], 1)
        lc = max(stats[cat]["landing_count"], 1)
        stats[cat]["success_rate"] = stats[cat]["success"] / t
        stats[cat]["fall_rate"] = stats[cat]["fall"] / t
        stats[cat]["mean_landing_area"] = stats[cat]["landing_sum"] / lc

    return stats


# ---------------------------------------------------------------------------
#  Policy Loading
# ---------------------------------------------------------------------------
def load_policy(env, agent_cfg, checkpoint_path: str, device: str, sample: bool = False):
    """Load a trained PPO policy from checkpoint."""
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    ppo_runner.load(checkpoint_path)
    if sample:
        policy = ppo_runner.alg.actor_critic.act
    else:
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    return policy, ppo_runner


# ---------------------------------------------------------------------------
#  Rollout Engine
# ---------------------------------------------------------------------------
def run_rollout(
    env,
    policy,
    num_steps: int,
    tracker: EnvTracker,
    foothold_mode: str = "none",
) -> dict:
    """Run a deterministic rollout and collect per-episode metrics.

    Args:
        env: The wrapped Isaac Lab environment.
        policy: Callable mapping observations → actions.
        num_steps: Total environment steps to run.
        tracker: EnvTracker instance for recording per-env state.
        foothold_mode: "continuous" | "coarse" | "none" — for logging purposes.

    Returns:
        A dict with collected episode-level metrics.
    """
    obs, _ = env.get_observations()
    global_step = 0
    device = env.unwrapped.device

    # ── Reset tracking at the beginning of rollout ──
    tracker.episode_start_step.zero_()
    tracker.num_waypoints_reached.zero_()
    tracker.min_dist_to_target.fill_(float("inf"))
    tracker.accumulated_safe_ratio_sum.zero_()
    tracker.accumulated_steps.zero_()
    tracker.termination_reason = [[] for _ in range(tracker.num_envs)]

    # ── Seed initial pos_command_w so first step of each env doesn't count as a waypoint ──
    cmd_mgr = env.unwrapped.command_manager
    base_vel_cmd = cmd_mgr.get_term("base_velocity")
    if hasattr(base_vel_cmd, "pos_command_w"):
        tracker.prev_pos_command_w = base_vel_cmd.pos_command_w.clone()

    # ── Run rollout ──
    while global_step < num_steps:
        with torch.inference_mode():
            actions = policy(obs)
            obs, rewards, dones, infos = env.step(actions)
            dones_cpu = dones.cpu()

        # Update per-env tracking
        _update_tracker_step(env, tracker, dones_cpu, global_step)

        global_step += 1
        if global_step % 1000 == 0:
            print(f"  [Rollout] Step {global_step}/{num_steps}")

    # ── Finalize: process any ongoing episodes ──
    _finalize_all_episodes(env, tracker, global_step)

    # ── Collect results ──
    results = {
        "foothold_mode": foothold_mode,
        "num_envs": tracker.num_envs,
        "num_steps": num_steps,
        "total_episodes": len(tracker.ep_terminations),
        "ep_terminations": tracker.ep_terminations,
        "ep_is_success": tracker.ep_is_success,
        "ep_terrain_types": tracker.ep_terrain_types,
        "ep_landing_areas": tracker.ep_landing_areas,
        "ep_num_waypoints": tracker.ep_num_waypoints,
    }
    return results


# ---------------------------------------------------------------------------
#  Termination Reason Detection (uses Isaac Lab's internal API)
# ---------------------------------------------------------------------------

def _get_episode_termination_reasons(
    env, env_ids: torch.Tensor
) -> list[str]:
    """Get the primary termination reason for each env in env_ids.

    Uses Isaac Lab's TerminationManager._last_episode_dones which records
    exactly which term(s) triggered at the end of the episode. This is the
    most accurate way to determine termination causes.

    Priority order (first match wins):
      1. base_contact   — torso touched ground
      2. bad_orientation — tilt exceeded limit
      3. root_height     — fell below minimum height
      4. terrain_out_bound — left terrain area
      5. dataset_exhausted — motion reference exhausted
      6. time_out         — episode length limit reached

    Returns:
        List of reason strings, one per env in env_ids.
    """
    term_mgr = env.unwrapped.termination_manager
    term_names = list(term_mgr._term_names)

    # Priority order for fall vs timeout classification
    fall_priority = ["base_contact", "bad_orientation", "root_height"]
    other_priority = ["terrain_out_bound", "dataset_exhausted", "time_out"]
    priority = fall_priority + other_priority

    # Get last episode dones for these envs
    last_dones = term_mgr._last_episode_dones[env_ids]  # (N, num_terms)

    reasons = []
    for i in range(len(env_ids)):
        reason = "time_out"  # default
        for prio_name in priority:
            if prio_name in term_names:
                idx = term_names.index(prio_name)
                if last_dones[i, idx]:
                    reason = prio_name
                    break
        reasons.append(reason)

    return reasons


def _get_termination_reason_single(env, env_idx: int) -> str:
    """Get termination reason for a single env index."""
    idx_tensor = torch.tensor([env_idx], device=env.unwrapped.device, dtype=torch.long)
    reasons = _get_episode_termination_reasons(env, idx_tensor)
    return reasons[0] if reasons else "time_out"


def _accumulate_safe_ratio_fallback(env, tracker: EnvTracker):
    """Compute per-step safe_ratio from volume points + contact sensors directly.

    Matches the logic in foothold() from instinctlab.envs.mdp.rewards.volume_points:
    uses contact_forces_cfg.body_ids to correctly select ankle bodies from the
    contact sensor, rather than hardcoding tensor positions.
    """
    vol_sensor = env.unwrapped.scene.sensors.get("leg_volume_points")
    contact_sensor = env.unwrapped.scene.sensors.get("contact_forces")
    if vol_sensor is None or contact_sensor is None:
        return
    if not hasattr(vol_sensor.data, "penetration_offset"):
        return

    # Resolve ankle body IDs the same way foothold() does
    from isaaclab.managers import SceneEntityCfg
    ankle_cfg = SceneEntityCfg("contact_forces", body_names=".*_ankle.*_link")
    ankle_cfg.resolve(env.unwrapped.scene)
    ankle_ids = ankle_cfg.body_ids  # list[int] or slice

    penetration = vol_sensor.data.penetration_offset  # (N, B, P, 3)
    depth = torch.norm(penetration, dim=-1)           # (N, B, P)
    is_safe = (depth <= 0.005).float()                # (N, B, P)
    safe_ratio = is_safe.mean(dim=-1)                 # (N, B)

    forces = contact_sensor.data.net_forces_w_history  # (N, T, B_all, 3)
    ankle_forces = forces[:, :, ankle_ids, :]          # (N, T, 2, 3)
    is_contact = torch.max(torch.norm(ankle_forces, dim=-1), dim=1)[0] > 1.0  # (N, 2)

    num_contact = is_contact.sum(dim=-1).clamp(min=1.0)
    mean_safe = (safe_ratio * is_contact.float()).sum(dim=-1) / num_contact
    tracker.accumulated_safe_ratio_sum += mean_safe


# ---------------------------------------------------------------------------
#  Tracker Step Update
# ---------------------------------------------------------------------------

def _update_tracker_step(env, tracker: EnvTracker, dones: torch.Tensor, global_step: int):
    """Update tracker after one env step.

    Detects when the robot actually REACHES a commanded target:
    - Monitors pos_command_w for resampling (new target assigned).
    - Before a new target is assigned, tracks whether robot got close enough
      (within PoseVelocityCommand's target_dis_threshold, default 0.4m).
    - When pos_command_w changes → if robot was ever close to the OLD target,
      increment num_waypoints_reached.
    """
    device = tracker.device

    cmd_mgr = env.unwrapped.command_manager
    base_vel_cmd = cmd_mgr.get_term("base_velocity")
    if not hasattr(base_vel_cmd, "pos_command_w"):
        tracker.accumulated_steps += 1.0
        return

    curr_pos = base_vel_cmd.pos_command_w  # (N, 3)
    delta = torch.norm(curr_pos - tracker.prev_pos_command_w, dim=-1)  # (N,)

    # Target was resampled (> 0.1m change)?
    new_target_mask = delta > 0.1

    if new_target_mask.any():
        # Before we overwrite prev_pos, check: did the robot reach the OLD target?
        # We need to know the min distance to the old target. We store this in
        # tracker.min_dist_to_target (which tracks min dist to CURRENT target).
        # If min_dist <= 0.4m, the robot REACHED the previous target.
        target_reached = tracker.min_dist_to_target <= 0.4  # target_dis_threshold
        tracker.num_waypoints_reached[new_target_mask] += target_reached[new_target_mask].long()
        # Reset min_dist for the new target
        tracker.min_dist_to_target[new_target_mask] = float("inf")
        # Update prev_pos
        tracker.prev_pos_command_w[new_target_mask] = curr_pos[new_target_mask].clone()

    # Track min distance to CURRENT target (whether or not it changed)
    root_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2]
    d = torch.norm(root_xy - curr_pos[:, :2], dim=-1)  # (N,)
    tracker.min_dist_to_target = torch.minimum(tracker.min_dist_to_target, d)
    tracker.accumulated_steps += 1.0

    # Accumulate safe_ratio from foothold stats (if available, from foothold reward)
    stats = getattr(env.unwrapped, "_foothold_stats", None)
    if stats is not None and "safe_ratio" in stats:
        safe_ratio = stats["safe_ratio"]  # (N, B)
        is_contact = stats.get("is_contact", torch.ones_like(safe_ratio))
        num_contact_feet = is_contact.sum(dim=-1).clamp(min=1.0)
        mean_safe_ratio = (safe_ratio * is_contact).sum(dim=-1) / num_contact_feet  # (N,)
        tracker.accumulated_safe_ratio_sum += mean_safe_ratio
    else:
        # Fallback: compute safe_ratio directly from volume points + contact sensors.
        # Uses the SAME body-id resolution as foothold() in volume_points.py.
        _accumulate_safe_ratio_fallback(env, tracker)

    # Handle episode terminations (per-env)
    done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
    if done_indices.numel() > 0:
        _finalize_episodes(env, tracker, done_indices, global_step)


def _finalize_episodes(env, tracker: EnvTracker, env_indices: torch.Tensor, global_step: int):
    """Record metrics for a batch of completed episodes.

    Success = num_waypoints_reached >= required_waypoints AND no fall.
    """
    n = len(env_indices)
    if n == 0:
        return

    reasons = _get_episode_termination_reasons(env, env_indices)
    fall_terms = {"base_contact", "bad_orientation", "root_height"}
    required_waypoints = args_cli.required_waypoints

    for i, env_idx in enumerate(env_indices.tolist()):
        reason = reasons[i]
        num_wp = tracker.num_waypoints_reached[env_idx].item()
        steps = tracker.accumulated_steps[env_idx].item()
        safe_sum = tracker.accumulated_safe_ratio_sum[env_idx].item()
        landing_area = safe_sum / max(steps, 1.0)

        is_success = (num_wp >= required_waypoints) and (reason not in fall_terms)

        terrain = tracker.terrain_type_per_env[env_idx]
        tracker.ep_terrain_types.append(terrain)
        tracker.ep_num_waypoints.append(num_wp)
        tracker.ep_terminations.append(reason)
        tracker.ep_landing_areas.append(landing_area)
        tracker.ep_is_success.append(is_success)

        # Reset accumulators for next episode
        # CRITICAL: seed prev_pos_command_w to the NEW episode's first target
        # (CommandManager.reset() has already assigned a new pos_command_w by now)
        cmd_mgr = env.unwrapped.command_manager
        base_vel_cmd = cmd_mgr.get_term("base_velocity")
        if hasattr(base_vel_cmd, "pos_command_w"):
            tracker.prev_pos_command_w[env_idx] = base_vel_cmd.pos_command_w[env_idx].clone()
        else:
            tracker.prev_pos_command_w[env_idx] = float("inf")
        tracker.num_waypoints_reached[env_idx] = 0
        tracker.min_dist_to_target[env_idx] = float("inf")
        tracker.accumulated_safe_ratio_sum[env_idx] = 0.0
        tracker.accumulated_steps[env_idx] = 0.0

        # Refresh terrain labels (curriculum may have changed terrain_levels on reset)
        terrain_names = list(env.unwrapped.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
        tracker.refresh_terrain_labels(env, terrain_names)


def _finalize_all_episodes(env, tracker: EnvTracker, global_step: int):
    """Finalize any ongoing episodes at end of evaluation rollout.

    These are NOT real timeouts — evaluation simply ended while the robot was still running.
    Label as 'evaluation_truncated' to distinguish from env-level time_out.
    """
    required_waypoints = args_cli.required_waypoints
    for env_idx in range(tracker.num_envs):
        if tracker.accumulated_steps[env_idx] > 0:
            num_wp = tracker.num_waypoints_reached[env_idx].item()
            steps = tracker.accumulated_steps[env_idx].item()
            safe_sum = tracker.accumulated_safe_ratio_sum[env_idx].item()
            landing_area = safe_sum / max(steps, 1.0)
            is_success = num_wp >= required_waypoints

            terrain = tracker.terrain_type_per_env[env_idx]
            tracker.ep_terrain_types.append(terrain)
            tracker.ep_num_waypoints.append(num_wp)
            tracker.ep_terminations.append("evaluation_truncated")
            tracker.ep_landing_areas.append(landing_area)
            tracker.ep_is_success.append(is_success)


# ---------------------------------------------------------------------------
#  Report Generation
# ---------------------------------------------------------------------------
def print_comparison_table(baseline_results: dict, ours_results: dict, paper_style: bool = True):
    """Print a paper-style comparison table (Table I).

    Args:
        baseline_results: Results from baseline run.
        ours_results: Results from "ours" run.
        paper_style: Use paper-like formatting (Ascent/Descent SR + Landing Area).
    """
    b_paper = baseline_results.get("paper_table", {})
    o_paper = ours_results.get("paper_table", {})

    print("\n" + "=" * 80)
    print("  EVALUATION RESULTS — Paper Table I Format")
    print("=" * 80)

    if paper_style and b_paper and o_paper:
        # Header
        hdr = f"{'Method':<30} {'Ascent SR':>12} {'Descent SR':>12} {'Landing Area':>14} {'Fall Rate':>12}"
        print(hdr)
        print("-" * len(hdr))

        b_label = baseline_results.get("foothold_mode", "Baseline")
        o_label = ours_results.get("foothold_mode", "Baseline + foothold")

        for label, paper in [(f"Baseline ({b_label})", b_paper), (f"Ours ({o_label})", o_paper)]:
            asc = paper.get("Ascent", {})
            desc = paper.get("Descent", {})
            asc_sr = asc.get("success_rate", 0.0)
            desc_sr = desc.get("success_rate", 0.0)
            asc_la = asc.get("mean_landing_area", 0.0)
            asc_fall = asc.get("fall_rate", 0.0)
            print(f"{label:<30} {asc_sr:>12.4f} {desc_sr:>12.4f} {asc_la:>14.4f} {asc_fall:>12.4f}")

    print("-" * 80)

    # Overall stats
    b_overall = baseline_results.get("success_rate", {})
    o_overall = ours_results.get("success_rate", {})
    b_sr = b_overall.get("overall", {})
    o_sr = o_overall.get("overall", {})

    print(f"\n{'Metric':<30} {'Baseline':>15} {'Ours':>15}")
    print("-" * 62)
    print(f"{'Overall Success Rate':<30} {b_sr.get('success_rate', 0):>15.4f} {o_sr.get('success_rate', 0):>15.4f}")
    print(f"{'Overall Fall Rate':<30} {b_sr.get('fall_rate', 0):>15.4f} {o_sr.get('fall_rate', 0):>15.4f}")

    b_la = baseline_results.get("landing_area", {}).get("overall/mean_landing_area", 0)
    o_la = ours_results.get("landing_area", {}).get("overall/mean_landing_area", 0)
    print(f"{'Mean Landing Area %':<30} {b_la:>15.4f} {o_la:>15.4f}")

    print(f"\n{'Total Episodes':<30} {b_overall.get('overall', {}).get('total_episodes', 0):>15} {o_overall.get('overall', {}).get('total_episodes', 0):>15}")
    print("=" * 80)


def print_per_terrain_breakdown(results: dict, label: str = ""):
    """Print per-terrain-type breakdown."""
    sr_data = results.get("success_rate", {})
    print(f"\n--- Per-Terrain Breakdown{f' ({label})' if label else ''} ---")
    hdr = f"{'Terrain Type':<30} {'Episodes':>8} {'Success':>10} {'Fall%':>8} {'Timeout%':>10} {'LandArea':>10}"
    print(hdr)
    print("-" * len(hdr))

    la_data = results.get("landing_area", {})
    terrain_keys = sorted([k for k in sr_data.keys() if k.startswith("terrain/")])

    for tk in terrain_keys:
        tname = tk.replace("terrain/", "")
        stats = sr_data[tk]
        la_key = f"terrain/{tname}/mean_landing_area"
        la_val = la_data.get(la_key, 0.0)
        print(f"{tname:<30} {stats.get('total', 0):>8} "
              f"{stats.get('success_rate', 0):>10.4f} "
              f"{stats.get('fall_rate', 0):>8.4f} "
              f"{stats.get('timeout_rate', 0):>10.4f} "
              f"{la_val:>10.4f}")


# ---------------------------------------------------------------------------
#  Main Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_single_policy(
    env_cfg,
    agent_cfg: InstinctRlOnPolicyRunnerCfg,
    checkpoint_path: str,
    task_name: str,
    num_envs: int,
    num_steps: int,
    seed: int,
    sample: bool = False,
    foothold_mode: str = "none",
    output_json: str | None = None,
) -> dict:
    """Run a full evaluation for a single policy.

    Returns a dict with all computed metrics.
    """
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"  Evaluating: {checkpoint_path}")
    print(f"  Foothold mode: {foothold_mode}")
    print(f"  Envs: {num_envs}, Steps: {num_steps}, Seed: {seed}")
    print(f"{'='*60}")

    # Create environment
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = InstinctRlVecEnvWrapper(env)

    # Load policy
    policy, _ = load_policy(env, agent_cfg, checkpoint_path, agent_cfg.device, sample)

    # Get terrain type names from terrain generator config
    terrain_gen_cfg = env_cfg.scene.terrain.terrain_generator

    # Apply terrain filter BEFORE gym.make() — actually modifies which terrains are generated
    if hasattr(args_cli, 'terrain_filter') and args_cli.terrain_filter:
        import copy
        allowed = set(t.strip() for t in args_cli.terrain_filter.split(","))
        original_sub_terrains = dict(terrain_gen_cfg.sub_terrains)
        filtered = {k: v for k, v in original_sub_terrains.items() if k in allowed}
        if not filtered:
            raise ValueError(
                f"No matching terrains for filter '{args_cli.terrain_filter}'. "
                f"Available: {list(original_sub_terrains.keys())}"
            )
        # Re-normalize proportions so they sum to the original total
        total_prop = sum(v.proportion for v in filtered.values())
        for cfg in filtered.values():
            cfg.proportion = cfg.proportion / total_prop
        terrain_gen_cfg.sub_terrains = filtered
        print(f"  Terrain filter applied: {list(filtered.keys())} "
              f"(env will only generate these terrains)")

    # Apply stair height override BEFORE gym.make()
    if args_cli.stair_height_max is not None:
        h_max = args_cli.stair_height_max
        for name, sub_cfg in terrain_gen_cfg.sub_terrains.items():
            if "pyramid_stairs" in name:
                sub_cfg.step_height_range = (0.05, h_max)
                print(f"  Stair height override: {name} step_height_max = {h_max}")

    if hasattr(terrain_gen_cfg, "sub_terrains"):
        terrain_type_names = list(terrain_gen_cfg.sub_terrains.keys())
    else:
        terrain_type_names = ["plane"]

    # Create tracker
    tracker = EnvTracker.create(env, terrain_type_names)

    # Run rollout
    t0 = time.time()
    rollout_results = run_rollout(env, policy, num_steps, tracker, foothold_mode)
    elapsed = time.time() - t0
    print(f"  Rollout complete in {elapsed:.1f}s ({num_steps / elapsed:.1f} steps/s)")

    # Compute metrics
    ep_terminations = rollout_results["ep_terminations"]
    ep_is_success = rollout_results["ep_is_success"]
    ep_terrain_types = rollout_results["ep_terrain_types"]
    ep_landing_areas = rollout_results["ep_landing_areas"]
    ep_num_waypoints = rollout_results["ep_num_waypoints"]

    sr_results = compute_success_rate(
        ep_terminations, ep_is_success, ep_terrain_types, terrain_type_names,
    )
    la_results = compute_landing_area_percentage(
        ep_landing_areas, ep_terrain_types, terrain_type_names
    )
    paper_table = compute_paper_table(
        ep_terminations, ep_is_success, ep_terrain_types, ep_landing_areas
    )

    # Compile final results
    final_results = {
        "config": {
            "checkpoint": checkpoint_path,
            "foothold_mode": foothold_mode,
            "num_envs": num_envs,
            "num_steps": num_steps,
            "seed": seed,
            "task": task_name,
        },
        "rollout_stats": {
            "total_episodes": len(ep_terminations),
            "elapsed_seconds": elapsed,
            "steps_per_second": num_steps / max(elapsed, 0.001),
        },
        "success_rate": sr_results,
        "landing_area": la_results,
        "paper_table": paper_table,
        # Raw data for further analysis
        "raw": {
            "ep_terminations": ep_terminations,
            "ep_is_success": ep_is_success,
            "ep_terrain_types": ep_terrain_types,
            "ep_landing_areas": ep_landing_areas,
            "ep_num_waypoints": ep_num_waypoints,
        },
    }

    # Print
    print_per_terrain_breakdown(final_results, label=foothold_mode)

    # Print summary using utils
    print_summary_report(final_results, label=foothold_mode)

    # Failure analysis
    failure_analysis = analyze_failure_cases(
        ep_terminations, ep_terrain_types, ep_is_success, ep_landing_areas
    )
    final_results["failure_analysis"] = failure_analysis
    print("\n--- Failure Analysis ---")
    print(f"  Total failures: {sum(failure_analysis['failure_by_reason'].values())}")
    print(f"  By reason: {failure_analysis['failure_by_reason']}")
    if failure_analysis["worst_terrains"]:
        print(f"  Worst terrains (top 3):")
        for tname, stats in failure_analysis["worst_terrains"][:3]:
            print(f"    {tname}: {stats['failure_rate']:.2%} "
                  f"({stats['failure_count']}/{stats['total_episodes']})")

    # Save JSON
    if output_json:
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
        # Filter out raw lists for JSON serialization
        json_safe = {k: v for k, v in final_results.items() if k != "raw"}
        with open(output_json, "w") as f:
            json.dump(json_safe, f, indent=2, default=str)
        print(f"\n  Results saved to: {output_json}")

    env.close()
    return final_results


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main():
    """Main entry point for evaluation script."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg: InstinctRlOnPolicyRunnerCfg = cli_args.parse_instinct_rl_cfg(args_cli.task, args_cli)

    # Determine foothold mode from env var (consistent with training)
    foothold_mode = os.environ.get("INSTINCTLAB_FOOTHOLD_MODE", "none")
    if foothold_mode != "none":
        print(f"[INFO] Foothold mode: {foothold_mode} "
              f"(weight={os.environ.get('INSTINCTLAB_FOOTHOLD_WEIGHT', 'default')})")

    # Determine log directory
    log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    # A/B Comparison Mode
    if args_cli.compare_baseline and args_cli.compare_ours:
        print("\n" + "=" * 80)
        print("  A/B COMPARISON MODE")
        print("=" * 80)

        # Baseline evaluation
        baseline_path = get_checkpoint_path(
            os.path.dirname(args_cli.compare_baseline) if os.path.isabs(args_cli.compare_baseline) else log_root_path,
            os.path.basename(args_cli.compare_baseline),
            args_cli.baseline_checkpoint,
        )
        # Run baseline without foothold
        old_mode = os.environ.get("INSTINCTLAB_FOOTHOLD_MODE", "none")
        os.environ["INSTINCTLAB_FOOTHOLD_MODE"] = "none"
        baseline_results = evaluate_single_policy(
            env_cfg=env_cfg,
            agent_cfg=agent_cfg,
            checkpoint_path=baseline_path,
            task_name=args_cli.task,
            num_envs=args_cli.num_envs,
            num_steps=args_cli.num_steps,
            seed=args_cli.seed,
            sample=args_cli.sample,
            foothold_mode="none",
            output_json=args_cli.output_json.replace(".json", "_baseline.json") if args_cli.output_json else None,
        )

        # Ours evaluation (with foothold)
        ours_path = get_checkpoint_path(
            os.path.dirname(args_cli.compare_ours) if os.path.isabs(args_cli.compare_ours) else log_root_path,
            os.path.basename(args_cli.compare_ours),
            args_cli.ours_checkpoint,
        )
        os.environ["INSTINCTLAB_FOOTHOLD_MODE"] = foothold_mode  # restore
        ours_results = evaluate_single_policy(
            env_cfg=env_cfg,
            agent_cfg=agent_cfg,
            checkpoint_path=ours_path,
            task_name=args_cli.task,
            num_envs=args_cli.num_envs,
            num_steps=args_cli.num_steps,
            seed=args_cli.seed,
            sample=args_cli.sample,
            foothold_mode=foothold_mode,
            output_json=args_cli.output_json.replace(".json", "_ours.json") if args_cli.output_json else None,
        )

        # Restore env var
        os.environ["INSTINCTLAB_FOOTHOLD_MODE"] = old_mode

        # Print comparison table
        print_comparison_table(baseline_results, ours_results)

        # Generate LaTeX table
        # Aggregate (single-run "aggregation" just uses the values directly)
        b_paper = baseline_results.get("paper_table", {})
        b_agg = {
            "Ascent SR": {"mean": b_paper.get("Ascent", {}).get("success_rate", 0), "std": 0},
            "Descent SR": {"mean": b_paper.get("Descent", {}).get("success_rate", 0), "std": 0},
            "Ascent Landing Area %": {"mean": b_paper.get("Ascent", {}).get("mean_landing_area", 0), "std": 0},
            "Descent Landing Area %": {"mean": b_paper.get("Descent", {}).get("mean_landing_area", 0), "std": 0},
            "Ascent Fall Rate": {"mean": b_paper.get("Ascent", {}).get("fall_rate", 0), "std": 0},
            "Descent Fall Rate": {"mean": b_paper.get("Descent", {}).get("fall_rate", 0), "std": 0},
            "Overall SR": {"mean": baseline_results.get("success_rate", {}).get("overall", {}).get("success_rate", 0), "std": 0},
            "Overall Fall Rate": {"mean": baseline_results.get("success_rate", {}).get("overall", {}).get("fall_rate", 0), "std": 0},
        }
        o_paper = ours_results.get("paper_table", {})
        o_agg = {
            "Ascent SR": {"mean": o_paper.get("Ascent", {}).get("success_rate", 0), "std": 0},
            "Descent SR": {"mean": o_paper.get("Descent", {}).get("success_rate", 0), "std": 0},
            "Ascent Landing Area %": {"mean": o_paper.get("Ascent", {}).get("mean_landing_area", 0), "std": 0},
            "Descent Landing Area %": {"mean": o_paper.get("Descent", {}).get("mean_landing_area", 0), "std": 0},
            "Ascent Fall Rate": {"mean": o_paper.get("Ascent", {}).get("fall_rate", 0), "std": 0},
            "Descent Fall Rate": {"mean": o_paper.get("Descent", {}).get("fall_rate", 0), "std": 0},
            "Overall SR": {"mean": ours_results.get("success_rate", {}).get("overall", {}).get("success_rate", 0), "std": 0},
            "Overall Fall Rate": {"mean": ours_results.get("success_rate", {}).get("overall", {}).get("fall_rate", 0), "std": 0},
        }

        latex_table = generate_latex_table(
            b_agg, o_agg,
            baseline_label=args_cli.baseline_label,
            ours_label=args_cli.ours_label,
        )
        print("\n--- LaTeX Table ---")
        print(latex_table)

        # Save LaTeX table
        latex_path = args_cli.output_json.replace(".json", "_table.tex") if args_cli.output_json else "eval_table.tex"
        with open(latex_path, "w") as f:
            f.write(latex_table)
        print(f"LaTeX table saved to: {latex_path}")

        # Save combined results
        if args_cli.output_json:
            combined = {
                "baseline": {k: v for k, v in baseline_results.items() if k != "raw"},
                "ours": {k: v for k, v in ours_results.items() if k != "raw"},
            }
            with open(args_cli.output_json, "w") as f:
                json.dump(combined, f, indent=2, default=str)
            print(f"\n  Combined results saved to: {args_cli.output_json}")

    else:
        # Single-policy evaluation
        agent_cfg.load_run = args_cli.load_run
        if agent_cfg.load_run is not None:
            if os.path.isabs(agent_cfg.load_run):
                resume_path = get_checkpoint_path(
                    os.path.dirname(agent_cfg.load_run),
                    os.path.basename(agent_cfg.load_run),
                    agent_cfg.load_checkpoint,
                )
            else:
                resume_path = get_checkpoint_path(
                    log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
                )
        else:
            raise RuntimeError("Please specify --load_run for single-policy evaluation.")

        results = evaluate_single_policy(
            env_cfg=env_cfg,
            agent_cfg=agent_cfg,
            checkpoint_path=resume_path,
            task_name=args_cli.task,
            num_envs=args_cli.num_envs,
            num_steps=args_cli.num_steps,
            seed=args_cli.seed,
            sample=args_cli.sample,
            foothold_mode=foothold_mode,
            output_json=args_cli.output_json,
        )

    print("\n✅ Evaluation complete.")


if __name__ == "__main__":
    main()
    simulation_app.close()
