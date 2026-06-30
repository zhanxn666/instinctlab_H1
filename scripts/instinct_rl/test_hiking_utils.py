"""Evaluation Utilities for Hiking in the Wild.

Provides helper functions for:
- Terrain type mapping (sub-terrain names → paper categories)
- Aggregated metric computation across multiple seeds
- LaTeX table generation
- Failure case analysis
- Foothold placement visualization data export
"""

from collections import defaultdict
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
#  Terrain Classification
# ---------------------------------------------------------------------------

# Mapping from sub-terrain config names to paper categories
# Based on the ROUGH_TERRAINS_CFG in parkour_env_cfg.py
TERRAIN_CLASSIFICATION = {
    # Stair Ascent (pyramid stairs — going up)
    "pyramid_stairs": "Stair Ascent",
    "pyramid_stairs_high": "Stair Ascent (High)",
    # Stair Descent (inverted pyramid stairs — going down)
    "pyramid_stairs_inv": "Stair Descent",
    "pyramid_stairs_inv_high": "Stair Descent (High)",
    # Gaps
    "square_gaps": "Deep Gap",
    # Boxes / Platforms
    "boxes": "Platform (Boxes)",
    "mesh_boxes": "Platform (Mesh Boxes)",
    # Rough terrain (flat with Perlin noise)
    "perlin_rough": "Rough Flat",
    "perlin_rough_stand": "Rough Flat (Stand)",
    # Sloped
    "hf_pyramid_slope_inv": "Slope",
}


def classify_terrain(terrain_name: str) -> str:
    """Map a sub-terrain name to a paper-compatible category.

    Args:
        terrain_name: Raw sub-terrain config key (e.g., 'pyramid_stairs').

    Returns:
        Category string (e.g., 'Stair Ascent', 'Stair Descent', 'Rough Flat').
    """
    return TERRAIN_CLASSIFICATION.get(terrain_name, f"Other ({terrain_name})")


def is_ascent_terrain(terrain_name: str) -> bool:
    """Check if terrain qualifies as stair ascent.

    NOTE: pyramid_stairs forms a pyramid (edges → up → center peak).
    Robot spawns at center → going forward = going DOWN.
    pyramid_stairs_inv is inverted (center → down → edges).
    Robot spawns at center → going forward = going UP.
    Therefore: pyramid_stairs_inv = ascent, pyramid_stairs = descent.
    """
    return "pyramid_stairs" in terrain_name and "inv" in terrain_name


def is_descent_terrain(terrain_name: str) -> bool:
    """Check if terrain qualifies as stair descent."""
    return "pyramid_stairs" in terrain_name and "inv" not in terrain_name


def is_gap_terrain(terrain_name: str) -> bool:
    """Check if terrain has gaps."""
    return "gap" in terrain_name


def is_platform_terrain(terrain_name: str) -> bool:
    """Check if terrain has platforms/boxes."""
    return "box" in terrain_name


# ---------------------------------------------------------------------------
#  Multi-Seed Aggregation
# ---------------------------------------------------------------------------

def aggregate_across_seeds(
    all_run_results: list[dict], label: str = ""
) -> dict[str, dict[str, float]]:
    """Aggregate evaluation metrics across multiple random seeds.

    Args:
        all_run_results: List of result dicts from evaluate_single_policy().
        label: Optional label for this group of runs.

    Returns:
        Dict with mean and std for each metric, e.g.:
        {
            "Ascent SR": {"mean": 0.85, "std": 0.03},
            "Descent SR": {"mean": 0.72, "std": 0.05},
            ...
        }
    """
    # Collect per-run paper table metrics
    all_ascent_sr = []
    all_descent_sr = []
    all_ascent_la = []
    all_descent_la = []
    all_ascent_fall = []
    all_descent_fall = []
    all_overall_sr = []
    all_overall_fall = []

    for results in all_run_results:
        paper = results.get("paper_table", {})
        ascent = paper.get("Ascent", {})
        descent = paper.get("Descent", {})

        all_ascent_sr.append(ascent.get("success_rate", 0.0))
        all_descent_sr.append(descent.get("success_rate", 0.0))
        all_ascent_la.append(ascent.get("mean_landing_area", 0.0))
        all_descent_la.append(descent.get("mean_landing_area", 0.0))
        all_ascent_fall.append(ascent.get("fall_rate", 0.0))
        all_descent_fall.append(descent.get("fall_rate", 0.0))

        sr = results.get("success_rate", {}).get("overall", {})
        all_overall_sr.append(sr.get("success_rate", 0.0))
        all_overall_fall.append(sr.get("fall_rate", 0.0))

    _mean = np.mean
    _std = np.std

    return {
        "Ascent SR":  {"mean": _mean(all_ascent_sr), "std": _std(all_ascent_sr)},
        "Descent SR": {"mean": _mean(all_descent_sr), "std": _std(all_descent_sr)},
        "Ascent Landing Area %": {"mean": _mean(all_ascent_la), "std": _std(all_ascent_la)},
        "Descent Landing Area %": {"mean": _mean(all_descent_la), "std": _std(all_descent_la)},
        "Ascent Fall Rate": {"mean": _mean(all_ascent_fall), "std": _std(all_ascent_fall)},
        "Descent Fall Rate": {"mean": _mean(all_descent_fall), "std": _std(all_descent_fall)},
        "Overall SR":  {"mean": _mean(all_overall_sr), "std": _std(all_overall_sr)},
        "Overall Fall Rate": {"mean": _mean(all_overall_fall), "std": _std(all_overall_fall)},
    }


# ---------------------------------------------------------------------------
#  LaTeX Table Generation
# ---------------------------------------------------------------------------

def generate_latex_table(
    baseline_metrics: dict[str, dict[str, float]],
    ours_metrics: dict[str, dict[str, float]],
    baseline_label: str = "Baseline",
    ours_label: str = "Baseline + foothold",
) -> str:
    """Generate a LaTeX table in the style of the Hiking paper Table I.

    Args:
        baseline_metrics: Aggregated baseline metrics (from aggregate_across_seeds).
        ours_metrics: Aggregated "ours" metrics.
        baseline_label: Label for baseline method.
        ours_label: Label for "ours" method.

    Returns:
        LaTeX table string.
    """
    def fmt(mean, std=None):
        if std is not None and std > 0:
            return f"{mean:.3f} $\\pm$ {std:.3f}"
        return f"{mean:.3f}"

    rows = [
        (baseline_label,
         baseline_metrics["Ascent SR"]["mean"],
         baseline_metrics["Ascent SR"].get("std", 0),
         baseline_metrics["Descent SR"]["mean"],
         baseline_metrics["Descent SR"].get("std", 0),
         baseline_metrics["Ascent Landing Area %"]["mean"],
         baseline_metrics["Ascent Landing Area %"].get("std", 0),
         baseline_metrics["Ascent Fall Rate"]["mean"],
         baseline_metrics["Ascent Fall Rate"].get("std", 0)),
        (ours_label,
         ours_metrics["Ascent SR"]["mean"],
         ours_metrics["Ascent SR"].get("std", 0),
         ours_metrics["Descent SR"]["mean"],
         ours_metrics["Descent SR"].get("std", 0),
         ours_metrics["Ascent Landing Area %"]["mean"],
         ours_metrics["Ascent Landing Area %"].get("std", 0),
         ours_metrics["Ascent Fall Rate"]["mean"],
         ours_metrics["Ascent Fall Rate"].get("std", 0)),
    ]

    table = r"""\begin{table}[t]
\caption{Main evaluation results.}
\label{tab:results}
\centering
\begin{tabular}{p{0.25\linewidth} p{0.13\linewidth} p{0.13\linewidth} p{0.15\linewidth} p{0.12\linewidth}}
\hline
\textbf{Method} & \textbf{Ascent SR} & \textbf{Descent SR} & \textbf{Landing Area \%} & \textbf{Fall Rate} \\
\hline
"""
    for label, asc_sr, asc_std, desc_sr, desc_std, la, la_std, fall, fall_std in rows:
        asc_str = fmt(asc_sr, asc_std)
        desc_str = fmt(desc_sr, desc_std)
        la_str = fmt(la, la_std)
        fall_str = fmt(fall, fall_std)
        table += f"{label} & {asc_str} & {desc_str} & {la_str} & {fall_str} \\\\\n"

    table += r"""\hline
\end{tabular}
\end{table}
"""
    return table


# ---------------------------------------------------------------------------
#  Failure Case Analysis
# ---------------------------------------------------------------------------

def analyze_failure_cases(
    ep_terminations: list[str],
    ep_terrain_types: list[str],
    ep_is_success: list[bool],
    ep_landing_areas: list[float],
) -> dict:
    """Analyze failure patterns to understand where the policy struggles.

    Returns a dict with:
        - failure_by_terrain: per-terrain failure count and rate
        - failure_by_reason: per-reason count
        - failure_landing_area: mean landing area for failed episodes (diagnostic)
        - worst_terrains: terrains with highest failure rates, sorted
    """
    fall_terms = {"base_contact", "bad_orientation", "root_height"}

    failure_by_terrain: dict[str, dict] = defaultdict(lambda: {"total": 0, "failures": 0, "landing_areas": []})
    failure_by_reason: dict[str, int] = defaultdict(int)

    for i in range(len(ep_terminations)):
        term = ep_terminations[i]
        terrain = ep_terrain_types[i] if i < len(ep_terrain_types) else "unknown"
        success = ep_is_success[i] if i < len(ep_is_success) else False
        la = ep_landing_areas[i] if i < len(ep_landing_areas) else 0.0

        failure_by_terrain[terrain]["total"] += 1
        if not success:
            failure_by_terrain[terrain]["failures"] += 1
            failure_by_terrain[terrain]["landing_areas"].append(la)
            failure_by_reason[term] += 1

    # Compute failure rates
    failure_rates = {}
    for terrain, stats in failure_by_terrain.items():
        t = max(stats["total"], 1)
        las = stats["landing_areas"]
        failure_rates[terrain] = {
            "total_episodes": stats["total"],
            "failure_count": stats["failures"],
            "failure_rate": stats["failures"] / t,
            "mean_landing_area_on_failure": np.mean(las) if las else 0.0,
        }

    # Sort by failure rate (descending)
    worst_terrains = sorted(
        failure_rates.items(), key=lambda x: x[1]["failure_rate"], reverse=True
    )

    return {
        "failure_by_terrain": failure_rates,
        "failure_by_reason": dict(failure_by_reason),
        "worst_terrains": worst_terrains[:5],  # top 5 worst
    }


# ---------------------------------------------------------------------------
#  Foothold Placement Data Export
# ---------------------------------------------------------------------------

def export_foothold_placement_data(
    env,
    num_steps: int = 500,
    output_path: str = "foothold_placement.npz",
) -> None:
    """Export raw foothold placement data for offline visualization (similar to paper Fig.9).

    Records per-step:
        - Foot world positions (left/right ankle)
        - Safe ratio per foot
        - Penetration depth per volume point
        - Terrain height at foot location

    The exported .npz file can be used to generate scatter plots showing where
    the robot placed its feet relative to stair edges.

    NOTE: This requires running the policy for a few steps while recording data.
    Should be called while env is running.
    """
    data = {
        "step": [],
        "left_foot_pos": [],
        "right_foot_pos": [],
        "left_safe_ratio": [],
        "right_safe_ratio": [],
        "left_penetration_max": [],
        "right_penetration_max": [],
    }

    robot = env.unwrapped.scene["robot"]
    volume_sensor = env.unwrapped.scene.sensors.get("leg_volume_points")

    for step in range(num_steps):
        # Get foot positions (ankle links in world frame)
        ankle_body_names = ["left_ankle_link", "right_ankle_link"]
        body_ids = robot.find_bodies(ankle_body_names)[0]
        if len(body_ids) == 2:
            left_pos = robot.data.body_pos_w[0, body_ids[0]].cpu().numpy()
            right_pos = robot.data.body_pos_w[0, body_ids[1]].cpu().numpy()
        else:
            left_pos = right_pos = np.zeros(3)

        data["step"].append(step)
        data["left_foot_pos"].append(left_pos)
        data["right_foot_pos"].append(right_pos)

        # Get foothold stats
        if volume_sensor is not None:
            penetration = volume_sensor.data.penetration_offset  # (N, B, P, 3)
            depth = torch.norm(penetration, dim=-1)  # (N, B, P)
            if depth.shape[1] >= 2:
                # Per-foot stats
                data["left_safe_ratio"].append((depth[0, 0] <= 0.005).float().mean().cpu().item())
                data["right_safe_ratio"].append((depth[0, 1] <= 0.005).float().mean().cpu().item())
                data["left_penetration_max"].append(depth[0, 0].max().cpu().item())
                data["right_penetration_max"].append(depth[0, 1].max().cpu().item())
            else:
                for key in ["left_safe_ratio", "right_safe_ratio", "left_penetration_max", "right_penetration_max"]:
                    data[key].append(0.0)

    # Convert to numpy and save
    for key in data:
        data[key] = np.array(data[key])

    np.savez_compressed(output_path, **data)
    print(f"[INFO] Foothold placement data saved to: {output_path}")
    print(f"  Steps recorded: {num_steps}")
    print(f"  Shape: left_foot_pos={data['left_foot_pos'].shape}")


# ---------------------------------------------------------------------------
#  Summary Printer
# ---------------------------------------------------------------------------

def print_summary_report(results: dict, label: str = ""):
    """Print a human-readable summary of evaluation results."""
    print(f"\n{'='*70}")
    print(f"  EVALUATION SUMMARY {f'— {label}' if label else ''}")
    print(f"{'='*70}")

    cfg = results.get("config", {})
    print(f"  Checkpoint: {cfg.get('checkpoint', 'N/A')}")
    print(f"  Foothold:   {cfg.get('foothold_mode', 'N/A')}")
    print(f"  Envs: {cfg.get('num_envs', '?')}, Steps: {cfg.get('num_steps', '?')}")

    rollout = results.get("rollout_stats", {})
    print(f"  Episodes: {rollout.get('total_episodes', '?')}, "
          f"Time: {rollout.get('elapsed_seconds', 0):.1f}s")

    paper = results.get("paper_table", {})
    print(f"\n  {'Category':<20} {'SR':>8} {'Fall%':>8} {'LandArea%':>10}")
    print(f"  {'-'*46}")
    for cat in ["Ascent", "Descent", "Other"]:
        s = paper.get(cat, {})
        if s.get("total", 0) > 0:
            print(f"  {cat:<20} {s.get('success_rate', 0):>8.4f} "
                  f"{s.get('fall_rate', 0):>8.4f} "
                  f"{s.get('mean_landing_area', 0):>10.4f}")

    sr = results.get("success_rate", {}).get("overall", {})
    la = results.get("landing_area", {}).get("overall/mean_landing_area", 0)
    raw = results.get("raw", {})
    waypoints = raw.get("ep_num_waypoints", [])
    mean_wp = np.mean(waypoints) if waypoints else 0.0
    median_wp = np.median(waypoints) if waypoints else 0.0
    print(f"\n  Overall SR: {sr.get('success_rate', 0):.4f}  |  "
          f"Fall Rate: {sr.get('fall_rate', 0):.4f}  |  "
          f"Landing Area: {la:.4f}")
    print(f"  Waypoints: mean={mean_wp:.1f}  median={median_wp:.1f}")
    print(f"{'='*70}\n")
