#!/usr/bin/env python3
"""
Standalone test: verify AMP motion reference data for H1 19DOF.
Uses importlib to load only the needed sub-modules (no isaaclab __init__ chains).

Usage:
    conda activate instinctlab
    cd /home/e706/zhanxiangning/humanoid/InstinctLab
    python scripts/test_amp_motion_ref_19dof.py
"""

import importlib, importlib.util, os, sys, types

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ILA = "/home/e706/zhanxiangning/humanoid/IsaacLab/source/isaaclab/isaaclab/utils"
INS = os.path.join(REPO, "source", "instinctlab", "instinctlab", "utils")


def _load_file_as(name, path):
    """Load a .py file as module `name` via importlib, no __init__ chain."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# Step 0: create dummy isaaclab.utils package so `import isaaclab.utils.math` resolves
_isaaclab_utils = types.ModuleType("isaaclab.utils")
_isaaclab_utils.__path__ = [ILA]  # required for submodule imports
sys.modules["isaaclab.utils"] = _isaaclab_utils

# Step 1: isaaclab.utils sub-modules (pure math, no pxr/omni)
_math = _load_file_as("isaaclab.utils.math",   os.path.join(ILA, "math.py"))
_str  = _load_file_as("isaaclab.utils.string", os.path.join(ILA, "string.py"))

# Step 2: create dummy instinctlab package (bypass __init__ cascade)
_instinctlab = types.ModuleType("instinctlab")
_instinctlab.__path__ = [os.path.join(REPO, "source", "instinctlab", "instinctlab")]
sys.modules["instinctlab"] = _instinctlab
_instinctlab_utils = types.ModuleType("instinctlab.utils")
_instinctlab_utils.__path__ = [INS]
sys.modules["instinctlab.utils"] = _instinctlab_utils

# Step 3: instinctlab.utils sub-modules (depends on isaaclab.utils.math)
_imath = _load_file_as("instinctlab.utils.math", os.path.join(INS, "math.py"))

# Step 3: retarget_smpl_to_joint
_rtsj = _load_file_as("instinctlab.utils.retarget_smpl_to_joint",
                      os.path.join(INS, "retarget_smpl_to_joint.py"))

# Step 4: humanoid_ik (needs pytorch_kinematics)
_hik = _load_file_as("instinctlab.utils.humanoid_ik",
                     os.path.join(INS, "humanoid_ik.py"))

IK = _hik.HumanoidSmplRotationalIK
retarget = _rtsj.retarget_smpl_to_h1_joints

# ── Paths ──
AMASS = os.path.join(REPO, "data", "AMASS", "KIT", "424", "walking_medium01_poses.npz")
ASSETS = os.path.join(REPO, "source", "instinctlab", "instinctlab", "assets", "resources")
U19 = os.path.join(ASSETS, "h1_description", "urdf", "h1.urdf")
U45 = os.path.join(ASSETS, "h1_description", "urdf", "h1_with_hand.urdf")

print("=" * 70)
print("AMP Motion Reference Validation — H1 19DOF vs 45DOF")
print("=" * 70)
for label, p in [("AMASS", AMASS), ("19DOF URDF", U19), ("45DOF URDF", U45)]:
    ok = os.path.exists(p)
    print(f"  [{'OK' if ok else 'MISSING'}] {label}")
    if not ok:
        sys.exit(1)

# 1. Load AMASS
raw = np.load(AMASS, mmap_mode="r")
poses_t = torch.from_numpy(raw["poses"].copy()).float()
root_t = torch.from_numpy(raw["trans"].copy()).float()
fr = raw["mocap_framerate"].item()
s = poses_t[:, :72].reshape(-1, 24, 3)
nf = s.shape[0]
print(f"\nAMASS: {nf} frames @ {fr} Hz")

# 2. Raw retargetting → 45-element
ret, _ = retarget(s.contiguous(), hip_waist_mixing=1.0)
print(f"\nretarget_smpl_to_h1_joints → {ret.shape}")
print(f"  NaN={torch.isnan(ret).any().item()}, Inf={torch.isinf(ret).any().item()}, AllZero={(ret==0).all().item()}")

d19 = [0,1,2,3,4, 5,6,7,8,9, 10, 11,12,13,14, 28,29,30,31]
loco = []
all_ok = True
print(f"\n  {'Idx':>4s} {'Joint':<35s} {'nz%':>8s} {'|avg|':>10s} {'min':>8s} {'max':>8s}")
print(f"  {'─'*75}")
for idx in d19:
    nm = retarget.joint_names[idx]
    c = ret[:, idx]
    nz = (c.abs() > 1e-6).float().mean().item()
    ma = c.abs().mean().item()
    il = any(k in nm for k in ['hip','knee','ankle','torso'])
    if il: loco.append(nm)
    f = "✓" if nz > 0.01 else ("⚠️ 0" if not il else "❌ ZERO!")
    if nz < 0.01 and il: all_ok = False
    print(f"  {idx:4d} {nm:<35s} {nz:8.4f} {ma:10.6f} {c.min().item():+8.4f} {c.max().item():+8.4f}  {f}")

h = ret[:,15:28].abs().sum() + ret[:,32:45].abs().sum()
print(f"\n  Hand joints abs sum: {h:.6f} (≈0 expected)")

# 3. IK 19DOF
print("\n" + "─" * 70); print("IK 19DOF (h1.urdf)"); print("─" * 70)
ik19 = IK(robot_chain=U19, smpl_root_in_robot_link_name="pelvis",
          retargetting_func_core=retarget, hip_waist_mixing=0.9,
          translation_scaling=0.9, translation_height_offset=0.0)
print(f"  joints ({len(ik19.joint_names)}): {ik19.joint_names}")
jp19, _ = ik19(s, root_t)
print(f"  joint_pos={jp19.shape}")
print(f"  NaN={torch.isnan(jp19).any().item()}, Inf={torch.isinf(jp19).any().item()}, AllZero={(jp19==0).all().item()}")

ok19 = True
print(f"\n  {'#':>3s} {'Joint':<30s} {'nz%':>8s} {'|avg|':>10s} {'min':>8s} {'max':>8s}")
print(f"  {'─'*68}")
for i in range(jp19.shape[1]):
    c = jp19[:,i]; nm = ik19.joint_names[i]
    nz = (c.abs() > 1e-6).float().mean().item(); ma = c.abs().mean().item()
    il = any(k in nm for k in ['hip','knee','ankle','torso'])
    f = "✓" if nz > 0.01 else ("⚠️ 0" if not il else "❌ ZERO!")
    if nz < 0.01 and il: ok19 = False
    print(f"  {i:3d} {nm:<30s} {nz:8.4f} {ma:10.6f} {c.min().item():+8.4f} {c.max().item():+8.4f}  {f}")

# 4. IK 45DOF
print("\n" + "─" * 70); print("IK 45DOF (h1_with_hand.urdf) — cross-check"); print("─" * 70)
ik45 = IK(robot_chain=U45, smpl_root_in_robot_link_name="pelvis",
          retargetting_func_core=retarget, hip_waist_mixing=0.9,
          translation_scaling=0.9, translation_height_offset=0.0)
jp45, _ = ik45(s, root_t)
print(f"  joints={len(ik45.joint_names)}, joint_pos={jp45.shape}")
mm = False
print(f"\n  Cross-check: |19dof − 45dof| max diff")
for nm in ik19.joint_names:
    if nm in ik45.joint_names:
        d = (jp19[:,ik19.joint_names.index(nm)]-jp45[:,ik45.joint_names.index(nm)]).abs().max().item()
        t = "✓" if d < 1e-4 else "❌ MISMATCH!"
        if d >= 1e-4: mm = True
        print(f"    {nm:<30s} {d:.8f}  {t}")

# 5. Sample
print(f"\n  Sample frames (first 5, 19DOF):")
for f in range(min(5,nf)):
    vs = " | ".join(f"{jp19[f,ik19.joint_names.index(n)].item():+.4f}" for n in loco)
    print(f"    frame {f}: {vs}")

# Summary
print("\n" + "=" * 70); print("SUMMARY"); print("=" * 70)
ap = True
for lb, ok in [("Raw retargetting: loco non-zero", all_ok),
               ("IK 19DOF: loco non-zero", ok19),
               ("Cross-check: 19DOF == 45DOF", not mm)]:
    print(f"  {'✅' if ok else '❌'} {lb}")
    if not ok: ap = False
print()
if ap:
    print("  ✅✅✅ ALL PASSED — motion reference pipeline works correctly for 19DOF.")
    print("  → Problem is NOT in AMP motion data.")
    print("  → Check reward weights, action scale, or policy/discriminator instead.")
else:
    print("  ❌ MOTION REFERENCE DATA IS CORRUPTED for 19DOF!")
print()
