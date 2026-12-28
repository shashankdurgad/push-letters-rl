"""UR5e arm for the demo (Isaac Sim's own asset)."""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

UR_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
UR5E_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur5e/ur5e.usd",
                               rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                               articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16)),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(zip(UR_JOINTS, [0.0, -1.7, 2.0, -1.87, -1.57, 0.0]))),
    actuators={"arm": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=4000.0, damping=400.0)},
)
