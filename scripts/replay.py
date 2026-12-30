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


# follow camera: F switches it on and off, 1 and 2 choose the view (behind the robot, from its right side)
FOLLOW_KEY = ord("f")
CAMERA_DISTANCE = 1.2  # m from the trunk
CAMERA_PITCH = -20.0  # deg, looking slightly down
SIDE_CAMERA_PITCH = -10.0  # deg, almost level: the legs and the ground contacts are visible
CAMERA_SMOOTHING = 0.1  # share of the new heading and height taken per action (about 0.15 s at 60 Hz)


def third_person_view(position: tuple[float, float, float], heading: float) -> tuple[float, float, float, list[float]]:
    """Arguments of resetDebugVisualizerCamera for a camera behind a trunk heading `heading` [rad].
    PyBullet puts the camera on the -y side of the target for cameraYaw = 0 deg and turns it with the
    yaw, so the camera is behind a trunk heading along +x (heading 0) at cameraYaw = -90 deg.
    """
    return CAMERA_DISTANCE, math.degrees(heading) - 90.0, CAMERA_PITCH, list(position)

def side_view(position: tuple[float, float, float], heading: float) -> tuple[float, float, float, list[float]]:
    """As third_person_view, for a camera on the right side of the trunk (the robot walks to the right)."""
    return CAMERA_DISTANCE, math.degrees(heading), SIDE_CAMERA_PITCH, list(position)


VIEWS = {"behind": third_person_view, "side": side_view}
VIEW_KEYS = {ord("1"): "behind", ord("2"): "side"}


class SmoothedPose:
    """Position and heading of the trunk; the height and the heading are smoothed, so its wobble does not shake the view."""
    def __init__(self, robot: Robot, client_id: int):
        self.robot = robot
        self.client_id = client_id
        self.direction: np.ndarray | None = None
        self.target: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        self.direction = None  # smoothed (cos, sin) of the heading
        self.target = None  # trunk position, height smoothed

    def update(self) -> tuple[tuple[float, float, float], float]:
        position, orientation = p.getBasePositionAndOrientation(self.robot.robot_id, physicsClientId=self.client_id)
        heading = p.getEulerFromQuaternion(orientation)[2]
        direction, target = np.array([math.cos(heading), math.sin(heading)]), np.array(position)
        if self.direction is None:
            self.direction, self.target = direction, target
        else:
            self.direction += CAMERA_SMOOTHING * (direction - self.direction)
            # x and y without smoothing: at 3 m/s it would keep the camera 0.4 m behind the robot
            target[2] = self.target[2] + CAMERA_SMOOTHING * (target[2] - self.target[2])
            self.target = target
        return tuple(self.target), math.atan2(self.direction[1], self.direction[0])


class FollowCamera:
    """Policy wrapper: the GUI camera follows the robot, from behind (key 1) or from its side (key 2); F switches
    the following on and off.

    Following starts switched on. While it is off the mouse moves the camera as usual.
    """

    def __init__(self, policy, robot: Robot, client_id: int, following: bool = True, view: str = "behind"):
        self.policy = policy
        self.client_id = client_id
        self.following = following
        self.view = view
        self.pose = SmoothedPose(robot, client_id)

    def __call__(self, observation):
        keys = p.getKeyboardEvents(physicsClientId=self.client_id)
        if keys.get(FOLLOW_KEY, 0) & p.KEY_WAS_TRIGGERED:
            self.following = not self.following
            self.pose.reset()  # no smoothing from a stale view
        for key, view in VIEW_KEYS.items():
            if keys.get(key, 0) & p.KEY_WAS_TRIGGERED:
                self.view = view
        if self.following:
            self.follow()
        return self.policy(observation)

    def follow(self) -> None:
        distance, yaw, pitch, look_at = VIEWS[self.view](*self.pose.update())
        p.resetDebugVisualizerCamera(distance, yaw, pitch, look_at, physicsClientId=self.client_id)


RECORDING_SIZE = (1920, 1080)  # pixels
RECORDING_QUALITY = 8  # of imageio: 0-10, its default 5 blurs thin moving legs
FIELD_OF_VIEW = 60.0  # deg


class VideoRecorder:
    """Policy wrapper that records every view of `writers` (a name in VIEWS -> a video writer), one frame per action.
    The recorded cameras follow the robot on their own, whatever the camera of the window shows.
    """
    def __init__(self, policy, robot: Robot, writers: dict, size: tuple[int, int], client_id: int):
        self.policy = policy
        self.writers = writers
        self.width, self.height = size
        self.client_id = client_id
        self.pose = SmoothedPose(robot, client_id)
        self.projection = p.computeProjectionMatrixFOV(FIELD_OF_VIEW, self.width / self.height, 0.05, 300.0)

    def __call__(self, observation):
        pose = self.pose.update()
        for view, writer in self.writers.items():
            writer.append_data(self.frame(*VIEWS[view](*pose)))
        return self.policy(observation)

    def frame(self, distance: float, yaw: float, pitch: float, look_at: list[float]) -> np.ndarray:
        view_matrix = p.computeViewMatrixFromYawPitchRoll(look_at, distance, yaw, pitch, 0, 2)
        image = p.getCameraImage(self.width, self.height, view_matrix, self.projection,
                                 renderer=p.ER_BULLET_HARDWARE_OPENGL, physicsClientId=self.client_id)
        return np.reshape(np.array(image[2], dtype=np.uint8), (self.height, self.width, 4))[:, :, :3]


def connect_window(recording: bool) -> int:
    """GUI server. PyBullet renders getCameraImage at the size of the WINDOW (1024 x 768 by default) and only repeats
    pixels to reach a larger requested size, so a recording needs a window at least as large as its frames."""
    if not recording:
        return p.connect(p.GUI)
    width, height = RECORDING_SIZE
    client = p.connect(p.GUI, options=f"--width={width} --height={height}")
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)  # no side panels
    window = p.getDebugVisualizerCamera(physicsClientId=client)[:2]
    if window[0] < width or window[1] < height:
        print(f"WARNING: the window has only {window[0]} x {window[1]} pixels, so the {width} x {height} recording "
              f"will be blurred; use a larger screen or a smaller RECORDING_SIZE")
    return client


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
    client = connect_window(arguments.record is not None)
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

    # camera following the robot
    realtime_policy = FollowCamera(realtime_policy, robot, client)
    print("Keys in the simulation window: F - the camera follows the robot on/off, 1 - from behind, 2 - from the side")

    if arguments.record is not None:
        recording_path = PROJECT_ROOT / "figures" / arguments.series / arguments.run_name
        fps = 1 / (dt * training_config.episode_params.k)
        recording_path.mkdir(parents=True, exist_ok=True)
        # macro_block_size=1 keeps 1920 x 1080 (by default the height is stretched to a multiple of 16: 1088)
        writers = {view: imageio.get_writer(recording_path / f"{arguments.record}_{view}.mp4", fps=fps,
                                            macro_block_size=1, quality=RECORDING_QUALITY)
                   for view in arguments.views}
        realtime_policy = VideoRecorder(realtime_policy, robot, writers, RECORDING_SIZE, client)
        try:
            metrics = run_episode(robot, env, realtime_policy, dt, training_config.episode_params, goal_seed)
        finally:
            for writer in writers.values():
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
    parser.add_argument("--record", type=str, default=None, help="record the replay to figures/<series>/<run_name>/<RECORD>_<view>.mp4")
    parser.add_argument("--views", nargs="+", choices=list(VIEWS), default=list(VIEWS),
                        help="views to record, one file each (default: all)")
    args = parser.parse_args()

    main(args)


