from dataclasses import replace
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation.simulation import SimulationData, connect_and_configure_simulation

client = connect_and_configure_simulation(SimulationData(dt=1 / 480))
spec = replace(A1_ROBOT_SPEC, control_mode="position_offset", use_fixed_base=True)
robot = Robot(spec, [0.0, 0.0, 1.0], client)
for output in (0.5, 1.0, -1.0):
    targets = dict(zip(robot.moving_joints, robot.joint_targets([output] * 12)))
    print(output, targets["FR_upper_joint"], targets["FR_lower_joint"])




