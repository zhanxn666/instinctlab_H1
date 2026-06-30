"""Customized Unitree H1 19-DoF asset definitions for Isaac Sim."""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

__file_dir__ = os.path.dirname(os.path.realpath(__file__))


H1_19DOF_JOINTS = [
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

H1_19DOF_LINKS = [
	"pelvis",
	"left_hip_yaw_link",
	"left_hip_roll_link",
	"left_hip_pitch_link",
	"left_knee_link",
	"left_ankle_link",
	"right_hip_yaw_link",
	"right_hip_roll_link",
	"right_hip_pitch_link",
	"right_knee_link",
	"right_ankle_link",
	"torso_link",
	"left_shoulder_pitch_link",
	"left_shoulder_roll_link",
	"left_shoulder_yaw_link",
	"left_elbow_link",
	"right_shoulder_pitch_link",
	"right_shoulder_roll_link",
	"right_shoulder_yaw_link",
	"right_elbow_link",
	"logo_link",
	"d435_left_imager_link",
	"d435_rgb_module_link",
	"mid360_link",
]

H1_19DOF_SYMMETRY_JOINTS = {
	"left_hip_yaw_joint": "right_hip_yaw_joint",
	"left_hip_roll_joint": "right_hip_roll_joint",
	"left_hip_pitch_joint": "right_hip_pitch_joint",
	"left_knee_joint": "right_knee_joint",
	"left_ankle_joint": "right_ankle_joint",
	"right_hip_yaw_joint": "left_hip_yaw_joint",
	"right_hip_roll_joint": "left_hip_roll_joint",
	"right_hip_pitch_joint": "left_hip_pitch_joint",
	"right_knee_joint": "left_knee_joint",
	"right_ankle_joint": "left_ankle_joint",
	"torso_joint": "torso_joint",
	"left_shoulder_pitch_joint": "right_shoulder_pitch_joint",
	"left_shoulder_roll_joint": "right_shoulder_roll_joint",
	"left_shoulder_yaw_joint": "right_shoulder_yaw_joint",
	"left_elbow_joint": "right_elbow_joint",
	"right_shoulder_pitch_joint": "left_shoulder_pitch_joint",
	"right_shoulder_roll_joint": "left_shoulder_roll_joint",
	"right_shoulder_yaw_joint": "left_shoulder_yaw_joint",
	"right_elbow_joint": "left_elbow_joint",
}

H1_19DOF_FLIP_SIGN_JOINTS = [
	"left_hip_yaw_joint",
	"left_hip_roll_joint",
	"right_hip_yaw_joint",
	"right_hip_roll_joint",
	"torso_joint",
	"left_shoulder_roll_joint",
	"left_shoulder_yaw_joint",
	"right_shoulder_roll_joint",
	"right_shoulder_yaw_joint",
]

H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_MAPPING = [
	5,
	6,
	7,
	8,
	9,
	0,
	1,
	2,
	3,
	4,
	10,
	15,
	16,
	17,
	18,
	11,
	12,
	13,
	14,
]

H1_19DOF_SYMMETRIC_AUGMENTATION_JOINT_REVERSE_BUF = [
	-1,
	-1,
	1,
	1,
	1,
	-1,
	-1,
	1,
	1,
	1,
	-1,
	1,
	-1,
	-1,
	1,
	1,
	-1,
	-1,
	1,
]

H1_19DOF_DEFAULT_JOINT_POS = {
	"left_hip_yaw_joint": 0.0,
	"left_hip_roll_joint": 0.0,
	"left_hip_pitch_joint": -0.2,
	"left_knee_joint": 0.4,
	"left_ankle_joint": -0.2,
	"right_hip_yaw_joint": 0.0,
	"right_hip_roll_joint": 0.0,
	"right_hip_pitch_joint": -0.2,
	"right_knee_joint": 0.4,
	"right_ankle_joint": -0.2,
	"torso_joint": 0.0,
	"left_shoulder_pitch_joint": 0.2,
	"left_shoulder_roll_joint": 0.2,
	"left_shoulder_yaw_joint": 0.0,
	"left_elbow_joint": 0.6,
	"right_shoulder_pitch_joint": 0.2,
	"right_shoulder_roll_joint": -0.2,
	"right_shoulder_yaw_joint": 0.0,
	"right_elbow_joint": 0.6,
}

h1_19dof_actuators = {
	"legs": DelayedPDActuatorCfg(
		joint_names_expr=[
			".*_hip_yaw_joint",
			".*_hip_roll_joint",
			".*_hip_pitch_joint",
			".*_knee_joint",
			"torso_joint",
		],
		effort_limit={
			".*_hip_yaw_joint": 200.0,
			".*_hip_roll_joint": 200.0,
			".*_hip_pitch_joint": 200.0,
			".*_knee_joint": 300.0,
			"torso_joint": 200.0,
		},
		velocity_limit={
			".*_hip_yaw_joint": 23.0,
			".*_hip_roll_joint": 23.0,
			".*_hip_pitch_joint": 23.0,
			".*_knee_joint": 14.0,
			"torso_joint": 23.0,
		},
		stiffness={
			".*_hip_yaw_joint": 200.0,
			".*_hip_roll_joint": 200.0,
			".*_hip_pitch_joint": 200.0,
			".*_knee_joint": 300.0,
			"torso_joint": 200.0,
		},
		damping={
			".*_hip_yaw_joint": 5.0,
			".*_hip_roll_joint": 5.0,
			".*_hip_pitch_joint": 5.0,
			".*_knee_joint": 5.0,
			"torso_joint": 5.0,
		},
		armature=0.01,
		min_delay=0,
		max_delay=1,
	),
	"feet": DelayedPDActuatorCfg(
		joint_names_expr=[".*_ankle_joint"],
		effort_limit=40.0,
		velocity_limit=9.0,
		stiffness=40.0,
		damping=2.0,
		armature=0.01,
		min_delay=0,
		max_delay=1,
	),
	"arms": DelayedPDActuatorCfg(
		joint_names_expr=[
			".*_shoulder_pitch_joint",
			".*_shoulder_roll_joint",
			".*_shoulder_yaw_joint",
			".*_elbow_joint",
		],
		effort_limit={
			".*_shoulder_pitch_joint": 40.0,
			".*_shoulder_roll_joint": 40.0,
			".*_shoulder_yaw_joint": 18.0,
			".*_elbow_joint": 18.0,
		},
		velocity_limit={
			".*_shoulder_pitch_joint": 9.0,
			".*_shoulder_roll_joint": 9.0,
			".*_shoulder_yaw_joint": 20.0,
			".*_elbow_joint": 20.0,
		},
		stiffness={
			".*_shoulder_pitch_joint": 20.0,
			".*_shoulder_roll_joint": 20.0,
			".*_shoulder_yaw_joint": 20.0,
			".*_elbow_joint": 20.0,
		},
		damping={
			".*_shoulder_pitch_joint": 0.5,
			".*_shoulder_roll_joint": 0.5,
			".*_shoulder_yaw_joint": 0.5,
			".*_elbow_joint": 0.5,
		},
		armature=0.01,
		min_delay=0,
		max_delay=1,
	),
}

h1_19dof_action_scale = {}
for actuator_cfg in h1_19dof_actuators.values():
	effort = actuator_cfg.effort_limit
	stiffness = actuator_cfg.stiffness
	joint_names = actuator_cfg.joint_names_expr
	if not isinstance(effort, dict):
		effort = {joint_name: effort for joint_name in joint_names}
	if not isinstance(stiffness, dict):
		stiffness = {joint_name: stiffness for joint_name in joint_names}
	for joint_name in joint_names:
		if joint_name in effort and joint_name in stiffness and stiffness[joint_name]:
			h1_19dof_action_scale[joint_name] = 0.25 * effort[joint_name] / stiffness[joint_name]


H1_19DOF_CFG = ArticulationCfg(
	spawn=sim_utils.UrdfFileCfg(
		asset_path=os.path.join(__file_dir__, "resources", "h1_description", "urdf", "h1.urdf"),
		replace_cylinders_with_capsules=False,
		merge_fixed_joints=False,
		fix_base=False,
		self_collision=False,
		activate_contact_sensors=True,
	),
	init_state=ArticulationCfg.InitialStateCfg(
		pos=(0.0, 0.0, 1.05),
		joint_pos=H1_19DOF_DEFAULT_JOINT_POS,
		joint_vel={".*": 0.0},
	),
	soft_joint_pos_limit_factor=0.95,
	actuators=h1_19dof_actuators,
)
H1_19DOF_CFG.spawn.joint_drive.gains.stiffness = None


H1_19DOF_POPSICLE_CFG = ArticulationCfg(
	spawn=sim_utils.UrdfFileCfg(
		fix_base=False,
		replace_cylinders_with_capsules=True,
		asset_path=os.path.join(__file_dir__, "resources", "h1_description", "urdf", "h1.urdf"),
		activate_contact_sensors=True,
		rigid_props=sim_utils.RigidBodyPropertiesCfg(
			disable_gravity=False,
			retain_accelerations=False,
			linear_damping=0.0,
			angular_damping=0.0,
			max_linear_velocity=1000.0,
			max_angular_velocity=1000.0,
			max_depenetration_velocity=1.0,
		),
		articulation_props=sim_utils.ArticulationRootPropertiesCfg(
			enabled_self_collisions=False,
			solver_position_iteration_count=8,
			solver_velocity_iteration_count=4,
		),
		joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
			gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
		),
	),
	init_state=ArticulationCfg.InitialStateCfg(
		pos=(0.0, 0.0, 1.05),
		joint_pos=H1_19DOF_DEFAULT_JOINT_POS,
		joint_vel={".*": 0.0},
	),
	soft_joint_pos_limit_factor=0.95,
	actuators=h1_19dof_actuators,
)