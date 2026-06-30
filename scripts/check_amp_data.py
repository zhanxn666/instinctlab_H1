#!/usr/bin/env python3
"""
Check if AMP motion reference data for H1 19DOF has non-zero joint positions.
Usage: conda activate instinctlab && python scripts/check_amp_data.py
"""
import os, sys

# ── mock pxr (pure Python, never imported by Isaac Sim) ──
import types
_pxr = types.ModuleType("pxr")
sys.modules["pxr"] = _pxr
# Usd submodule
_pxr_usd = types.ModuleType("pxr.Usd")
_pxr_usd.Prim = object
sys.modules["pxr.Usd"] = _pxr_usd
# UsdGeom submodule
_pxr_geom = types.ModuleType("pxr.UsdGeom")
_pxr_geom.Mesh = object
sys.modules["pxr.UsdGeom"] = _pxr_geom
# Gf submodule
_pxr_gf = types.ModuleType("pxr.Gf")
sys.modules["pxr.Gf"] = _pxr_gf

# ── paths ──
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISAACLAB_SRC = "/home/e706/zhanxiangning/humanoid/IsaacLab_official/source"
INSTINCTLAB_SRC = os.path.join(REPO, "source")

for p in [ISAACLAB_SRC, INSTINCTLAB_SRC]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── imports ──
import importlib
import numpy as np
import torch

import isaaclab.utils.math
import isaaclab.utils.string

# now instinctlab submodules (load directly to bypass __init__ cascade)
_imath = importlib.import_module("instinctlab.utils.math")
_rtsj  = importlib.import_module("instinctlab.utils.retarget_smpl_to_joint")
_hik   = importlib.import_module("instinctlab.utils.humanoid_ik")

retarget = _rtsj.retarget_smpl_to_h1_joints
IK = _hik.HumanoidSmplRotationalIK

# ── find a sample AMASS file ──
def find_npz(root):
    for dirpath, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith("_poses.npz"):
                return os.path.join(dirpath, fn)
    return None

AMASS = find_npz(os.path.join(REPO, "data", "AMASS"))
if AMASS is None:
    print("❌ No AMASS npz found"); sys.exit(1)

ASSETS = os.path.join(REPO, "source", "instinctlab", "instinctlab", "assets", "resources")
U19 = os.path.join(ASSETS, "h1_description", "urdf", "h1.urdf")
U45 = os.path.join(ASSETS, "h1_description", "urdf", "h1_with_hand.urdf")

for lbl, p in [("AMASS file", AMASS), ("19DOF URDF", U19)]:
    if not os.path.exists(p):
        print(f"❌ {lbl} not found: {p}"); sys.exit(1)

# ── test ──
raw = np.load(AMASS, mmap_mode="r")
poses = raw["poses"]
print(f"File: {os.path.basename(AMASS)}  poses.shape={poses.shape}  keys={list(raw.keys())}")

n_joints = 24  # SMPL
s = torch.from_numpy(poses[:, :n_joints*3].copy()).reshape(-1, n_joints, 3).float()
root_t = torch.from_numpy(raw["trans"].copy()).float() if "trans" in raw else torch.zeros(s.shape[0], 3)
nf = s.shape[0]
print(f"Frames: {nf}")

# 1. Raw retargetting → (N, 45) tensor
ret, _ = retarget(s.contiguous(), hip_waist_mixing=1.0)
print(f"\nretarget_smpl_to_h1_joints → {ret.shape}")
print(f"  NaN={torch.isnan(ret).any().item()}  AllZero={(ret==0).all().item()}")

# 2. Check 19DOF indices
d19 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,28,29,30,31]
print(f"\n  {'Idx':>4s} {'Joint':<35s} {'nz%':>8s} {'|avg|':>10s} {'min':>8s} {'max':>8s}")
bad = 0
for idx in d19:
    nm = retarget.joint_names[idx]
    c = ret[:, idx]
    nz = (c.abs() > 1e-6).float().mean().item()
    ma = c.abs().mean().item()
    il = any(k in nm for k in ['hip','knee','ankle','torso'])
    if nz < 0.01 and il:
        bad += 1; m = "❌"
    elif nz < 0.01:
        m = "⚠️"
    else:
        m = "✓"
    print(f"  {idx:4d} {nm:<35s} {nz:8.4f} {ma:10.6f} {c.min().item():+8.4f} {c.max().item():+8.4f}  {m}")

# 3. IK 19DOF
print(f"\n─── IK 19DOF ───")
ik19 = IK(robot_chain=U19, smpl_root_in_robot_link_name="pelvis",
          retargetting_func_core=retarget, hip_waist_mixing=0.9,
          translation_scaling=0.9, translation_height_offset=0.0)
jp19, _ = ik19(s, root_t)
print(f"joint_pos shape={jp19.shape}  NaN={torch.isnan(jp19).any().item()}")

bad_ik = 0
for i in range(jp19.shape[1]):
    c = jp19[:,i]; nm = ik19.joint_names[i]
    nz = (c.abs() > 1e-6).float().mean().item()
    il = any(k in nm for k in ['hip','knee','ankle','torso'])
    if nz < 0.01 and il:
        bad_ik += 1; m = "❌"
    elif nz < 0.01:
        m = "⚠️"
    else:
        m = "✓"
    print(f"  [{i:2d}] {nm:<30s} nz={nz:.4f} avg={c.abs().mean():.4f}  {m}")

# 4. Compare 19DOF vs 45DOF for common joints
if os.path.exists(U45):
    print(f"\n─── Cross-check with 45DOF ───")
    ik45 = IK(robot_chain=U45, smpl_root_in_robot_link_name="pelvis",
              retargetting_func_core=retarget, hip_waist_mixing=0.9,
              translation_scaling=0.9, translation_height_offset=0.0)
    jp45, _ = ik45(s, root_t)
    for nm in ik19.joint_names:
        if nm in ik45.joint_names:
            d = (jp19[:,ik19.joint_names.index(nm)] - jp45[:,ik45.joint_names.index(nm)]).abs().max().item()
            ok = "✓" if d < 1e-4 else "❌"
            print(f"  {nm:<30s} max_diff={d:.8f}  {ok}")

# ── summary ──
print()
if bad == 0 and bad_ik == 0:
    print("✅ ALL locomotion joints have non-zero motion data. AMP data is fine.")
    print("   Problem is NOT in the motion reference pipeline.")
else:
    print(f"❌ {bad} raw / {bad_ik} IK joints are zero — AMP data may be broken!")
