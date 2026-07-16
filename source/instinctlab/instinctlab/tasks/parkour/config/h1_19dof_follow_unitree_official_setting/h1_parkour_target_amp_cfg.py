import copy
import os

from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

import instinctlab.tasks.parkour.mdp as mdp

from instinctlab.assets.unitree_h1_19dof_follow_unitree_official_setting import (
    H1_19DOF_LINKS,
    H1_19DOF_POPSICLE_CFG,
    H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_MAPPING,
    H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_REVERSE_BUF,
    h1_19dof_action_scale,
)
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinctlab.motion_reference.utils import motion_interpolate_bilinear
from instinctlab.sensors import NoisyGroupedRayCasterCameraCfg, get_link_prim_targets
from instinctlab.tasks.parkour.config.parkour_env_cfg import ROUGH_TERRAINS_CFG, ParkourEnvCfg
from instinctlab.utils.humanoid_ik import HumanoidSmplRotationalIK
from instinctlab.utils.retarget_smpl_to_joint import retarget_smpl_to_h1_joints

__file_dir__ = os.path.dirname(os.path.realpath(__file__))
_repo_root = os.path.abspath(os.path.join(__file_dir__, "../../../../../../.."))
_default_amass_root = os.path.join(_repo_root, "data", "AMASS")
_default_motion_selection_file = os.path.join(
    _repo_root,
    "data",
    "AMASS_selections",
    "parkour_motion_without_run.yaml",
)

H1_CFG = copy.deepcopy(H1_19DOF_POPSICLE_CFG)
H1_CFG.init_state.pos = (0.0, 0.0, 1.05)


@configclass
class AmassMotionCfg(AmassMotionCfgBase):
    path = os.environ.get("INSTINCTLAB_PARKOUR_AMASS_ROOT", _default_amass_root)
    clip_joint_ref_to_robot_limits = True
    retargetting_func = HumanoidSmplRotationalIK
    retargetting_func_kwargs = dict(
        robot_chain=H1_CFG.spawn.asset_path,
        smpl_root_in_robot_link_name="pelvis",
        retargetting_func_core=retarget_smpl_to_h1_joints,
        translation_scaling=0.9,
        translation_height_offset=0.0,
    )
    filtered_motion_selection_filepath = os.environ.get(
        "INSTINCTLAB_PARKOUR_MOTION_LIST", _default_motion_selection_file
    )
    motion_start_from_middle_range = [0.0, 0.9]
    motion_start_height_offset = 0.0
    ensure_link_below_zero_ground = False
    buffer_device = "cpu"
    motion_interpolate_func = motion_interpolate_bilinear
    velocity_estimation_method = "frontward"


motion_reference_cfg = MotionReferenceManagerCfg(
    prim_path="{ENV_REGEX_NS}/Robot/pelvis",
    robot_model_path=H1_CFG.spawn.asset_path,
    reference_prim_path=None,
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],
    symmetric_augmentation_joint_mapping=H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_MAPPING,
    symmetric_augmentation_joint_reverse_buf=H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_REVERSE_BUF,
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={
        "run_walk": AmassMotionCfg(),
    },
    link_of_interests=[
        "pelvis",
        "torso_link",
        "left_shoulder_pitch_link",
        "right_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_link",
        "right_ankle_link",
    ],
    mp_split_method="Even",
)


ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for sub_terrain_name, sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.items():
    sub_terrain_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class H1ParkourRoughEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.viewer = ViewerCfg(
            eye=[8.0, 8.0, 6.0],
            origin_type="asset_root",
            env_index=0,
            asset_name="robot",
        )
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.robot = H1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.left_height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/left_ankle_link"
        self.scene.right_height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/right_ankle_link"
        self.scene.leg_volume_points.prim_path = "{ENV_REGEX_NS}/Robot/.*_ankle_link"
        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link/d435_rgb_module_link"
        self.scene.camera.offset = NoisyGroupedRayCasterCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        )
        direct_robot_links = [
            link
            for link in H1_19DOF_LINKS
            if link
            not in {
                "d435_left_imager_link",
                "d435_rgb_module_link",
                "logo_link",
                "mid360_link",
            }
        ]
        self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(direct_robot_links))
        self.scene.motion_reference = motion_reference_cfg
        self.actions.joint_pos.scale = h1_19dof_action_scale

        rewards_cfg = self.rewards.rewards
        rewards_cfg.feet_air_time.params["sensor_cfg"].body_names = ".*_ankle_link" # .* means Any characters
        rewards_cfg.feet_slide.params["sensor_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_slide.params["asset_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_flat_ori.params["sensor_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_flat_ori.params["asset_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_at_plane.params["contact_sensor_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_at_plane.params["asset_cfg"].body_names = ".*_ankle_link"
        rewards_cfg.feet_close_xy.params["asset_cfg"].body_names = ".*_ankle_link"
        # ── Joint-level reward overrides for 19DOF (no hand joints) ──
        rewards_cfg.freeze_upper_body.params["asset_cfg"].joint_names = [
            ".*_shoulder_.*",
            ".*_elbow_joint",
            "torso_joint",
        ]
        rewards_cfg.undesired_contacts.params["sensor_cfg"].body_names = "(?!.*_ankle_link).*"

        # ── BeamDojo-style foothold reward configuration (optional) ──
        # Controlled via environment variables:
        #   INSTINCTLAB_FOOTHOLD_MODE  = "none" (default) | "continuous" | "coarse"
        #   INSTINCTLAB_FOOTHOLD_WEIGHT = float
        _foothold_mode = os.environ.get("INSTINCTLAB_FOOTHOLD_MODE", "none")
        if _foothold_mode == "continuous":
            _fw = float(os.environ.get("INSTINCTLAB_FOOTHOLD_WEIGHT", "-0.05"))
            rewards_cfg.foothold.weight = _fw
            rewards_cfg.foothold_coarse.weight = 0.0
        elif _foothold_mode == "coarse":
            _fw = float(os.environ.get("INSTINCTLAB_FOOTHOLD_WEIGHT", "-0.03"))
            rewards_cfg.foothold.weight = 0.0
            rewards_cfg.foothold_coarse.weight = _fw
        # else "none": keep defaults (weight=0.0) — foothold disabled

        # ── Reward weight overrides: prevent "stand still" local optimum ──
        # Without hand joints, the robot discovers it can survive full episodes
        # by barely moving, because is_alive (+3.0) dominates tracking rewards.
        # Override weights to make velocity tracking more attractive.
        rewards_cfg.track_lin_vel_xy_exp.weight = 4.0   # was 2.0 — stronger incentive to match commanded speed
        rewards_cfg.track_ang_vel_z_exp.weight = 4.0    # was 2.0 — stronger incentive to match commanded turn
        # rewards_cfg.dont_wait.weight = -2.0              # was -0.5 — heavier penalty for ignoring forward command
        # rewards_cfg.is_alive.weight = 1.0                # was 3.0 — reduce survival bias so robot prefers moving


@configclass
class H1ParkourRoughEnvCfg_PLAY(H1ParkourRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.viewer = ViewerCfg(
            eye=[8.0, 8.0, 6.0],
            origin_type="asset_root",
            env_index=0,
            asset_name="robot",
        )

        self.scene.env_spacing = 2.5
        self.episode_length_s = 10
        self.terminations.root_height = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 10

        self.scene.leg_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.commands.base_velocity.patch_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }


@configclass
class H1ParkourEnvCfg(H1ParkourRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()


@configclass
class H1ParkourEnvCfg_PLAY(H1ParkourRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
