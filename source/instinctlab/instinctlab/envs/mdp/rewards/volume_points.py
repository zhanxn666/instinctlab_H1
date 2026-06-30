from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Sequence

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from instinctlab.sensors import VolumePoints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def volume_points_penetration(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, tolerance: float = 0.0
) -> torch.Tensor:
    """Penalize the penetration of volume points into the environment."""
    # extract the used quantities (to enable type-hinting)
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    penetration = penetration.flatten(1, 2)  # (N, B_*P_, 3)
    penetration_depth = torch.norm(penetration, dim=-1)  # (N, B_*P_)
    in_obstacle = (penetration_depth > tolerance).float()  # (N, B_*P_)
    points_vel = volume_sensor.data.points_vel_w  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    points_vel = points_vel.flatten(1, 2)  # (N, B_*P_, 3)
    points_vel_norm = torch.norm(points_vel, dim=-1)  # (N, B_*P_)
    velocity_times_penetration = in_obstacle * (points_vel_norm + 1e-6) * penetration_depth  # (N, B_*P_)

    return torch.sum(velocity_times_penetration, dim=-1)


def step_safety(
    env: ManagerBasedRLEnv,
    volume_points_cfg: SceneEntityCfg,
    contact_forces_cfg: SceneEntityCfg,
    epsilon: float = 1e-5,
    once: bool = False,
) -> torch.Tensor:
    """A log based reward to encourage the robot to make contacts with no penetration to the virtual obstacles.
    Inspired by Deep Tracking Control and Robot Parkour Learning and Humanoid Parkour Learning.
    NOTE: make sure the contact forces sensor is selected for that the volume points sensors are interested in.
    aka. The number of selected bodies in the contact forces sensor should be the same as the number of selected bodies
    in all volume points sensors.
    NOTE: Be aware of the body order.
    """
    # extract the used quantities (to enable type-hinting)
    volume_sensor: VolumePoints = env.scene.sensors[volume_points_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_forces_cfg.name]
    # compute the reward
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    penetration_depth = torch.norm(penetration, dim=-1)  # (N, B_, P_)
    penetration_depth_max = torch.max(penetration_depth, dim=-1)[0]  # (N, B_)
    if once:
        contacts = contact_sensor.compute_first_contact(env.step_dt)[:, contact_forces_cfg.body_ids]  # (N, B_)
    else:
        contact_forces = contact_sensor.data.net_forces_w_history[:, :, contact_forces_cfg.body_ids, :]  # (N, T, B_, 3)
        contacts = torch.norm(contact_forces, dim=-1).max(dim=1)[0] > 1.0  # (N, B_)

    rewards = -torch.log(penetration_depth_max + epsilon) * contacts
    return torch.sum(rewards, dim=-1)


def foothold(
    env: ManagerBasedRLEnv,
    volume_points_cfg: SceneEntityCfg,
    contact_forces_cfg: SceneEntityCfg,
    epsilon: float = 0.005,
) -> torch.Tensor:
    """BeamDojo-style continuous foothold reward (safe-point-ratio version).

    This reward encourages the robot to place its feet on safe, flat regions of the
    terrain rather than on edges.  It matches the **continuous** formulation from the
    BeamDojo paper:

        r_foothold = - Σ_{i=1}^{2} C_i · (1 - safe_ratio_i)

    where ``safe_ratio_i = (1 / n_i) · Σ_{j=1}^{n_i} 1{penetration_depth_{i,j} <= ε}``
    is the fraction of sole sample points on foot *i* that are *not* penetrating
    virtual obstacle edges (stair-step cylinders).

    **Key difference from the old "depth penalty" version:**
    The penalty is proportional to the **count / ratio** of unsafe points, NOT to
    how deep each point penetrates.  A foot with 50% of points slightly over an edge
    and a foot with 50% of points deeply buried both receive the same penalty (0.5),
    which aligns with the BeamDojo paper's counting-based design.

    Only feet that are in contact with the ground (``C_i = 1``) contribute to the
    penalty.  The return value is a positive penalty; the config weight should be
    negative (e.g., -0.05).

    Paper reference:
        "BeamDojo: Learning Agile Humanoid Locomotion on Risky Terrains"

    NOTE: Ensure the contact_forces body selection matches the volume_points body
          selection.  Both should target the ankle links (e.g., ".*_ankle.*_link").
    """
    volume_sensor: VolumePoints = env.scene.sensors[volume_points_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_forces_cfg.name]

    # ── 1.  Penetration depth per sole point  (N, B, P) ──
    penetration_offset = volume_sensor.data.penetration_offset  # (N, B, P, 3)
    penetration_depth = torch.norm(penetration_offset, dim=-1)   # (N, B, P)

    # ── 2.  Safe / unsafe classification per point ──
    # A point is SAFE when its penetration into edge cylinders is <= epsilon.
    # This corresponds to BeamDojo's 1{d_ij >= ε}  (d_ij ≡ distance-to-edge;
    # in our code large penetration ≈ close to edge, so the sign flips).
    is_safe_point = (penetration_depth <= epsilon).float()  # (N, B, P)  — 1=safe, 0=unsafe
    safe_ratio = is_safe_point.mean(dim=-1)                  # (N, B)      — per-foot safe ratio

    # Per-foot unsafe ratio (continuous, 0..1)
    unsafe_ratio = 1.0 - safe_ratio  # (N, B)

    # ── 3.  Contact mask  C_i ──
    contact_forces = contact_sensor.data.net_forces_w_history               # (N, T, B_contact, 3)
    contact_forces_selected = contact_forces[:, :, contact_forces_cfg.body_ids, :]  # (N, T, B, 3)
    is_contact = torch.max(
        torch.norm(contact_forces_selected, dim=-1), dim=1
    )[0] > 1.0  # (N, B)

    # ── 4.  Per-foot penalty  ──
    # penalty_i = C_i · unsafe_ratio_i   (only when foot is on the ground)
    per_foot_penalty = unsafe_ratio * is_contact.float()  # (N, B)

    # ── 5.  Store stats for logging (FootholdStatMonitorTerm) ──
    if not hasattr(env, "_foothold_stats"):
        env._foothold_stats = {}
    env._foothold_stats["safe_ratio"] = safe_ratio                # (N, B)
    env._foothold_stats["penalty_per_foot"] = per_foot_penalty    # (N, B)
    env._foothold_stats["is_contact"] = is_contact.float()        # (N, B)
    env._foothold_stats["unsafe_ratio"] = unsafe_ratio            # (N, B)  — for debugging

    # Total penalty summed over both feet  →  (N,)
    return per_foot_penalty.sum(dim=-1)


def foothold_coarse(
    env: ManagerBasedRLEnv,
    volume_points_cfg: SceneEntityCfg,
    contact_forces_cfg: SceneEntityCfg,
    epsilon: float = 0.005,
    unsafe_ratio_threshold: float = 0.3,
) -> torch.Tensor:
    """BeamDojo-style coarse-threshold foothold reward (ablation variant).

    This implements the discrete / thresholded formulation from the BeamDojo paper:

        r_foothold = - Σ_{i=1}^{2} C_i · 1( unsafe_ratio_i >= p% )

    where ``unsafe_ratio_i = (1 / n_i) · Σ_{j=1}^{n_i} 1{penetration_depth_{i,j} > ε}``
    and ``p%`` is ``unsafe_ratio_threshold`` (default 0.3 = 30%).

    A foot receives a fixed penalty of **1.0** only when the fraction of its sole points
    penetrating virtual obstacle edges exceeds the threshold.  This is a coarser signal
    than the continuous ``foothold`` reward above.

    Paper conclusion: the continuous safe-ratio version (``foothold``) is preferred;
    this coarse version is provided for ablation studies only.
    """
    volume_sensor: VolumePoints = env.scene.sensors[volume_points_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_forces_cfg.name]

    # ── 1.  Penetration depth per sole point  (N, B, P) ──
    penetration_offset = volume_sensor.data.penetration_offset  # (N, B, P, 3)
    penetration_depth = torch.norm(penetration_offset, dim=-1)   # (N, B, P)

    # ── 2.  Binary safe / unsafe classification ──
    is_unsafe_point = (penetration_depth > epsilon).float()  # (N, B, P)
    unsafe_ratio = is_unsafe_point.mean(dim=-1)               # (N, B)

    # ── 3.  Threshold: entire foot is "bad" if unsafe ratio >= p% ──
    foot_is_unsafe = (unsafe_ratio >= unsafe_ratio_threshold).float()  # (N, B)

    # ── 4.  Contact mask  C_i ──
    contact_forces = contact_sensor.data.net_forces_w_history
    contact_forces_selected = contact_forces[:, :, contact_forces_cfg.body_ids, :]
    is_contact = torch.max(
        torch.norm(contact_forces_selected, dim=-1), dim=1
    )[0] > 1.0  # (N, B)

    # ── 5.  Per-foot penalty (binary × contact) ──
    per_foot_penalty = foot_is_unsafe * is_contact.float()  # (N, B)

    # ── 6.  Store stats ──
    safe_ratio = 1.0 - unsafe_ratio  # (N, B)  — for consistency with foothold()
    if not hasattr(env, "_foothold_stats"):
        env._foothold_stats = {}
    env._foothold_stats["safe_ratio"] = safe_ratio             # (N, B)
    env._foothold_stats["penalty_per_foot"] = per_foot_penalty # (N, B)
    env._foothold_stats["is_contact"] = is_contact.float()     # (N, B)
    env._foothold_stats["unsafe_ratio"] = unsafe_ratio         # (N, B)

    return per_foot_penalty.sum(dim=-1)  # (N,)
