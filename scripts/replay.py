import argparse
import time
from pathlib import Path

import neat
import pybullet as p
from neat_walking_robot.environments import BaseEnvironment, create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import make_policy, run_episode, FITNESS, load_run_config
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

def main(arguments):
    # read run's training configuration and best genome
    run_dir = PROJECT_ROOT / "results" / arguments.series / arguments.run_name
    training_config, winner, neat_conf_path = load_run_config(run_dir)
    neat_config = load_neat_config(neat_conf_path)

    # create ANN from best genome
    net = neat.nn.FeedForwardNetwork.create(winner, neat_config)

    # create policy that runs realtime
    dt = training_config.simulation_data.dt
    policy = make_policy(net)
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

    # run episode
    metrics = run_episode(robot, env, realtime_policy, dt, training_config.episode_params)
    p.disconnect(physicsClientId=client)

    # results
    fitness = FITNESS[training_config.fitness_function](metrics, training_config.fitness_params)

    print(f"================METRICS================")
    print(metrics)
    print(f"=======================================")
    print(f"Winner's fitness: {fitness}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=str, required=True, help="subdirectory of results/ holding the run")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--delay", type=int, default=1)
    args = parser.parse_args()

    main(args)


