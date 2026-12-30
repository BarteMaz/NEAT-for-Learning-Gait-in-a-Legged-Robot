import argparse
import math
import time
from pathlib import Path

import neat
import numpy as np
import imageio
import pybullet as p

from neat_walking_robot.environments import BaseEnvironment, create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import make_policy, run_episode, FITNESS, load_run_config
from neat_walking_robot.training.episode_mechanics.goals import GoalParams, GoalTracker
from neat_walking_robot.training.config import load_pickle
from neat_walking_robot.analysis import episode_goal_seed
from neat_walking_robot.neat_setup import load_neat_config

def realtime(policy, delay):
    def wrapped(obs):
        time.sleep(delay)
        return policy(obs)
    return wrapped

def change_walls_opacity(env: BaseEnvironment, opacity: float, client_id: int) -> None:
    walls_id = [env.wall_back, env.wall_left, env.wall_right, env.wall_front]
    for wall in walls_id:
        p.changeVisualShape(wall, -1, rgbaColor=[0.0, 1.0, 0.0, opacity], physicsClientId=client_id)

def change_ground_texture(ground_id: int, texture: str, client_id: int) -> None:
    texture_id = p.loadTexture(texture, physicsClientId=client_id)
    p.changeVisualShape(
        ground_id,
        -1,
        textureUniqueId=texture_id,
        rgbaColor=[1.0, 1.0, 1.0, 1.0],
        physicsClientId=client_id
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# goal task: how many goals of the run's sequence are drawn (a run reaches at most
# max_speed * episode_time / distance of them, about 10 at 1 m/s, 30 s and 3 m)
GOAL_MARKERS = 20
PENDING_COLOR = [1.0, 0.6, 0.0, 0.5]  # orange: not reached yet
CURRENT_COLOR = [1.0, 0.0, 0.0, 0.9]  # red: the goal the robot chases now
REACHED_COLOR = [0.0, 0.8, 0.0, 0.5]  # green: reached


class GoalMarkers:
    """Policy wrapper that draws the run's goals on the ground and marks the reached ones live.

    The goal sequence depends only on the seed, the start, the heading at the start and the arena
    (training/goals.py), so on the first action, when the robot stands at run_episode's start pose,
    a separate GoalTracker computes it ahead by placing the base on every goal in turn. A second
    tracker then follows the robot: before every action the base is where it was after the previous
    action's physics steps, the pose run_episode used for its own update, so this tracker reaches the
    same goals, one action later than the episode.
    """

    def __init__(self, policy, robot: Robot, env: BaseEnvironment, goal_params: GoalParams, seed: int,
                 client_id: int, count: int = GOAL_MARKERS, action_time: float | None = None):
        self.policy = policy
        self.robot = robot
        self.env = env
        self.goal_params = goal_params
        self.seed = seed
        self.client_id = client_id
        self.count = count
        self.action_time = action_time  # needed with a hold at the goals (2026-12-21)
        self.arena = (env.params.track_length, env.params.track_width)
        self.tracker: GoalTracker | None = None
        self.markers: list[int] = []

    def __call__(self, observation):
        position, orientation = p.getBasePositionAndOrientation(self.robot.robot_id, physicsClientId=self.client_id)
        x, y = position[0], position[1]
        yaw = p.getEulerFromQuaternion(orientation)[2]
        if self.tracker is None:
            self.draw(x, y, yaw)
        else:
            _, reached = self.tracker.update(x, y)
            if reached:
                self.paint(self.tracker.goals_reached - 1, REACHED_COLOR)
                self.paint(self.tracker.goals_reached, CURRENT_COLOR)
        return self.policy(observation)

    def draw(self, x: float, y: float, yaw: float) -> None:
        route = GoalTracker(self.goal_params, self.arena, self.action_time)
        route.reset((x, y), yaw, self.seed)
        while len(route.goals) < self.count:
            route.update(*route.goal)
        previous = [x, y, self.env.get_ground_level(x, y) + 0.02]
        for number, (goal_x, goal_y) in enumerate(route.goals, start=1):
            z = self.env.get_ground_level(goal_x, goal_y) + 0.02
            shape = p.createVisualShape(p.GEOM_CYLINDER, radius=self.goal_params.reach_radius, length=0.02,
                                        rgbaColor=PENDING_COLOR, physicsClientId=self.client_id)
            self.markers.append(p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=-1,
                                                  baseVisualShapeIndex=shape, basePosition=[goal_x, goal_y, z],
                                                  physicsClientId=self.client_id))
            p.addUserDebugText(str(number), [goal_x, goal_y, z + 0.15], textColorRGB=[0, 0, 0], textSize=1.2,
                               physicsClientId=self.client_id)
            p.addUserDebugLine(previous, [goal_x, goal_y, z], lineColorRGB=[1.0, 0.6, 0.0], lineWidth=2,
                               physicsClientId=self.client_id)
            previous = [goal_x, goal_y, z]
        self.paint(0, CURRENT_COLOR)
        self.tracker = GoalTracker(self.goal_params, self.arena, self.action_time)
        self.tracker.reset((x, y), yaw, self.seed)

    def paint(self, index: int, color: list[float]) -> None:
        if index < len(self.markers):
            p.changeVisualShape(self.markers[index], -1, rgbaColor=color, physicsClientId=self.client_id)


class VideoRecorder:
    def __init__(self, policy, video_writer: imageio.core.format.Format.Writer, frame_width: int, frame_height: int, client_id: int):
        self.policy = policy
        self.writer = video_writer
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.client_id = client_id
        self.aspect_ratio = self.frame_width / self.frame_height
        self.fov = 60
        self.near = 0.01
        self.far = 100

    def __call__(self, observation):
        action = self.policy(observation)
        self.capture()
        return action

    def capture(self):
        view_matrix = p.getDebugVisualizerCamera(physicsClientId=self.client_id)[2]
        projection_matrix = p.computeProjectionMatrixFOV(self.fov, self.aspect_ratio, self.near, self.far)
        image = p.getCameraImage(
            width=self.frame_width,
            height=self.frame_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client_id
        )
        frame = np.reshape(np.array(image[2], dtype=np.uint8), (self.frame_height, self.frame_width, 4))[:,:,:3]
        self.writer.append_data(frame)


# follow camera: third person, behind and slightly above the trunk; F switches it on and off
FOLLOW_KEY = ord("f")
CAMERA_DISTANCE = 1.2  # m from the trunk
CAMERA_PITCH = -20.0  # deg, looking slightly down
CAMERA_SMOOTHING = 0.1  # share of the new heading and position taken per action (about 0.15 s at 60 Hz)


def third_person_view(position: tuple[float, float, float], heading: float) -> tuple[float, float, float, list[float]]:
    """Arguments of resetDebugVisualizerCamera for a camera behind a trunk heading `heading` [rad].

    PyBullet puts the camera on the -y side of the target for cameraYaw = 0 deg and turns it with the
    yaw, so the camera is behind a trunk heading along +x (heading 0) at cameraYaw = -90 deg.
    """
    return CAMERA_DISTANCE, math.degrees(heading) - 90.0, CAMERA_PITCH, list(position)


class FollowCamera:
    """Policy wrapper: the GUI camera follows the robot from behind (third person); F switches it on and off.

    Following starts switched on. While it is off the mouse moves the camera as usual. The heading and the
    target are smoothed, so the wobble of the trunk does not shake the view.
    """

    def __init__(self, policy, robot: Robot, client_id: int, following: bool = True):
        self.policy = policy
        self.robot = robot
        self.client_id = client_id
        self.following = following
        self.direction: np.ndarray | None = None  # smoothed (cos, sin) of the heading
        self.target: np.ndarray | None = None  # smoothed trunk position

    def __call__(self, observation):
        keys = p.getKeyboardEvents(physicsClientId=self.client_id)
        if keys.get(FOLLOW_KEY, 0) & p.KEY_WAS_TRIGGERED:
            self.following = not self.following
            self.direction, self.target = None, None  # no smoothing from a stale view
        if self.following:
            self.follow()
        return self.policy(observation)

    def follow(self) -> None:
        position, orientation = p.getBasePositionAndOrientation(self.robot.robot_id, physicsClientId=self.client_id)
        heading = p.getEulerFromQuaternion(orientation)[2]
        direction, target = np.array([math.cos(heading), math.sin(heading)]), np.array(position)
        if self.direction is None:
            self.direction, self.target = direction, target
        else:
            self.direction += CAMERA_SMOOTHING * (direction - self.direction)
            self.target += CAMERA_SMOOTHING * (target - self.target)
        smoothed_heading = math.atan2(self.direction[1], self.direction[0])
        distance, yaw, pitch, look_at = third_person_view(tuple(self.target), smoothed_heading)
        p.resetDebugVisualizerCamera(distance, yaw, pitch, look_at, physicsClientId=self.client_id)


def choose_genome(run_dir: Path, winner, generation: int | None):
    """(genome, its generation): the best genome of `generation` from most_fit_genomes.pkl, or for None
    the winner and the last generation whose best genome it is (the last one if it is in none)."""
    best_genomes = load_pickle(run_dir / "most_fit_genomes.pkl")
    if generation is None:
        generations = [i for i, g in enumerate(best_genomes) if g.key == winner.key]
        return winner, generations[-1] if generations else len(best_genomes) - 1
    if not 0 <= generation < len(best_genomes):
        raise ValueError(f"--generation {generation} outside the run's 0-{len(best_genomes) - 1}")
    return best_genomes[generation], generation


def main(arguments):
    # read run's training configuration and best genome
    run_dir = PROJECT_ROOT / "results" / arguments.series / arguments.run_name
    training_config, winner, neat_conf_path = load_run_config(run_dir)
    neat_config = load_neat_config(neat_conf_path)

    # genome: the winner, or with --generation the best genome of that generation (most_fit_genomes.pkl);
    # the goal seed is the one its generation was trained with (the run's seed unless the run drew new
    # goals every generation)
    genome, generation = choose_genome(run_dir, winner, arguments.generation)
    goal_seed = episode_goal_seed(training_config, generation)
    print(f"Genome {genome.key}, best of generation {generation}, saved fitness {genome.fitness:.4f}, goal seed {goal_seed}")

    # create ANN from the chosen genome
    net = neat.nn.FeedForwardNetwork.create(genome, neat_config)

    # create policy that runs realtime
    dt = training_config.simulation_data.dt
    policy = make_policy(net, training_config.episode_params)
    realtime_policy = realtime(policy, dt * training_config.episode_params.k * arguments.delay)

    # recreate simulation
    client = p.connect(p.GUI)
    prepare_simulation(training_config.simulation_data, client)
    env = create_environment(training_config.env_type, training_config.env_data, client, training_config.seed)
    robot = Robot(training_config.robot_spec, env.get_starting_pos(), client)

    # visual adjustments
    change_walls_opacity(env, 0.1, client)
    change_ground_texture(env.ground, "checker_blue.png", client)
    p.resetDebugVisualizerCamera(5.5, 0, -89.9, [0, 0, 0], physicsClientId=client)

    # goal task: the run's goals drawn on the ground and the reached ones marked live
    if training_config.episode_params.goal is not None:
        realtime_policy = GoalMarkers(realtime_policy, robot, env, training_config.episode_params.goal,
                                      goal_seed, client, action_time=training_config.episode_params.k * training_config.simulation_data.dt)

    # third person camera behind the robot, F switches following on and off
    realtime_policy = FollowCamera(realtime_policy, robot, client)
    print("F in the simulation window: the camera follows the robot on/off")

    if arguments.record is not None:
        recording_path = PROJECT_ROOT / "figures" / arguments.series / arguments.run_name
        fps = 1 / (dt * training_config.episode_params.k)
        recording_path.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(recording_path / f"{arguments.record}.mp4", fps=fps, macro_block_size=1)
        realtime_policy = VideoRecorder(realtime_policy, writer, 1920, 1080, client)
        try:
            metrics = run_episode(robot, env, realtime_policy, dt, training_config.episode_params, goal_seed)
        finally:
            writer.close()
    else:
        metrics = run_episode(robot, env, realtime_policy, dt, training_config.episode_params, goal_seed)
    p.disconnect(physicsClientId=client)

    # results
    fitness = FITNESS[training_config.fitness_function](metrics, training_config.fitness_params)

    print(f"================METRICS================")
    print(metrics)
    print(f"=======================================")
    print(f"Winner's fitness: {fitness}")
    if training_config.episode_params.goal is not None:
        print(f"Goals reached: {metrics.goals_reached}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=str, required=True, help="subdirectory of results/ holding the run")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--generation", type=int, default=None,
                        help="replay the best genome of this generation instead of the winner")
    parser.add_argument("--record", type=str, default=None, help="Record the replay of the best genome")
    args = parser.parse_args()

    main(args)


