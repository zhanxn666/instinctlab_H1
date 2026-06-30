#!/usr/bin/env python3
"""
Convert G1 29-DOF retargeted motion → H1 19-DOF joint space.

IMPORTANT: Output filename MUST end with '_retargetted.npz' so the motion loader
recognizes it as a pre-retargeted file and uses _read_retargetted_motion_file().

Usage:
    python convert_g1_to_h1_19dof.py \\
        --input data/AMASS/parkour_motion_without_run_retargetted.npz \\
        --output data/AMASS/parkour_motion_without_run_h1_19dof_retargetted.npz
"""

import argparse
import os
import numpy as np

# ── G1 joint order (as stored in the retargetted .npz) ──
G1_JOINT_NAMES = [
    "left_hip_pitch_joint",        # 0
    "left_hip_roll_joint",         # 1
    "left_hip_yaw_joint",          # 2
    "left_knee_joint",             # 3
    "left_ankle_pitch_joint",      # 4
    "left_ankle_roll_joint",       # 5  ← discard
    "right_hip_pitch_joint",       # 6
    "right_hip_roll_joint",        # 7
    "right_hip_yaw_joint",         # 8
    "right_knee_joint",            # 9
    "right_ankle_pitch_joint",     # 10
    "right_ankle_roll_joint",      # 11 ← discard
    "waist_yaw_joint",             # 12
    "waist_roll_joint",            # 13 ← discard
    "waist_pitch_joint",           # 14 ← discard
    "left_shoulder_pitch_joint",   # 15
    "left_shoulder_roll_joint",    # 16
    "left_shoulder_yaw_joint",     # 17
    "left_elbow_joint",            # 18
    "left_wrist_roll_joint",       # 19 ← discard
    "left_wrist_pitch_joint",      # 20 ← discard
    "left_wrist_yaw_joint",        # 21 ← discard
    "right_shoulder_pitch_joint",  # 22
    "right_shoulder_roll_joint",   # 23
    "right_shoulder_yaw_joint",    # 24
    "right_elbow_joint",           # 25
    "right_wrist_roll_joint",      # 26 ← discard
    "right_wrist_pitch_joint",     # 27 ← discard
    "right_wrist_yaw_joint",       # 28 ← discard
]

# ── H1 19-DOF target joint order ──
H1_19DOF_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_joint",
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# ── Mapping: H1_19DOF index → G1 source index ──
# Built from the joint lists above.
MAPPING_H1_TO_G1 = {
    "left_hip_yaw_joint":       2,   # G1 left_hip_yaw
    "left_hip_roll_joint":      1,   # G1 left_hip_roll
    "left_hip_pitch_joint":     0,   # G1 left_hip_pitch
    "left_knee_joint":          3,   # G1 left_knee
    "left_ankle_joint":         4,   # G1 left_ankle_pitch  (ankle_roll discarded)

    "right_hip_yaw_joint":      8,   # G1 right_hip_yaw
    "right_hip_roll_joint":     7,   # G1 right_hip_roll
    "right_hip_pitch_joint":    6,   # G1 right_hip_pitch
    "right_knee_joint":         9,   # G1 right_knee
    "right_ankle_joint":        10,  # G1 right_ankle_pitch (ankle_roll discarded)

    "torso_joint":              12,  # G1 waist_yaw (waist_roll & waist_pitch discarded)

    "left_shoulder_pitch_joint":  15,
    "left_shoulder_roll_joint":   16,
    "left_shoulder_yaw_joint":    17,
    "left_elbow_joint":           18,

    "right_shoulder_pitch_joint": 22,
    "right_shoulder_roll_joint":  23,
    "right_shoulder_yaw_joint":   24,
    "right_elbow_joint":          25,
}

# Build integer mapping array: g1_src_idx[i] = index in G1 array for H1 joint i
H1_TO_G1_IDX = np.array([MAPPING_H1_TO_G1[name] for name in H1_19DOF_JOINT_NAMES], dtype=np.int32)

# ── Fields that store joint-level data (shape = [T, num_g1_joints]) ──
JOINT_DATA_KEYS = ["joint_pos", "joint_vel"]


def validate_g1_names(file_joint_names: list[str]) -> None:
    """Check that the file's joint names match the expected G1 order."""
    file_names = [str(n) for n in file_joint_names]
    for i, (expected, actual) in enumerate(zip(G1_JOINT_NAMES, file_names)):
        if expected != actual:
            raise ValueError(
                f"Joint {i} mismatch: expected '{expected}', got '{actual}'. "
                f"This converter assumes the standard G1 29-DOF order."
            )


def convert(input_path: str, output_path: str) -> None:
    print(f"Loading: {input_path}")
    data = dict(np.load(input_path, allow_pickle=True, mmap_mode="r"))

    # Validate joint names
    file_joint_names = data["joint_names"]
    if isinstance(file_joint_names, np.ndarray):
        file_joint_names = file_joint_names.tolist()
    validate_g1_names(file_joint_names)
    print(f"  Source joints: {len(G1_JOINT_NAMES)} (G1 29-DOF) ✓")

    # Build output dict — copy scalar / non-joint fields as-is
    out = {}
    for key in data:
        if key in JOINT_DATA_KEYS:
            # Re-map joint dimension
            arr = np.array(data[key])  # (T, 29) or similar
            out[key] = arr[:, H1_TO_G1_IDX]  # (T, 19)
            print(f"  Remapped {key}: {arr.shape} → {out[key].shape}")
        elif key == "joint_names":
            out[key] = np.array(H1_19DOF_JOINT_NAMES, dtype=str)
        else:
            # Copy unchanged (framerate, base_pos_w, base_quat_w, etc.)
            out[key] = np.array(data[key]) if isinstance(data[key], np.ndarray) else data[key]

    # Verify
    assert out["joint_pos"].shape[1] == len(H1_19DOF_JOINT_NAMES) == 19, \
        f"Expected 19 joints, got {out['joint_pos'].shape[1]}"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, **out)
    print(f"Saved: {output_path}")
    print(f"  Output joints: {H1_19DOF_JOINT_NAMES}")
    print(f"  Frames: {out['joint_pos'].shape[0]}")


def main():
    parser = argparse.ArgumentParser(description="Convert G1 29-DOF retargeted motion → H1 19-DOF")
    parser.add_argument("--input", required=True, help="Path to G1 retargetted .npz file")
    parser.add_argument("--output", required=True, help="Path for output H1 19-DOF .npz file")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    convert(args.input, args.output)

    # Print YAML snippet for convenience
    print("\n── Add this to your motion selection YAML ──")
    print(f"selected_files:")
    print(f"  - {os.path.basename(args.output)}")


if __name__ == "__main__":
    main()
