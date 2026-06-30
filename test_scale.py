class DelayedPDActuatorCfg:
    def __init__(self, joint_names_expr, effort_limit, velocity_limit, stiffness, damping, armature, min_delay, max_delay):
        self.joint_names_expr = joint_names_expr
        self.effort_limit = effort_limit
        self.velocity_limit = velocity_limit
        self.stiffness = stiffness
        self.damping = damping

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

print(h1_19dof_action_scale)

