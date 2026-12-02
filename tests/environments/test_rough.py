"""Terrain generation and height queries specific to the rough environment (b)."""

import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.environments.rough import RoughEnvironment


def _height_profile(env, xs, ys):
    return np.array([[env.get_ground_level(x, y) for y in ys] for x in xs])


@pytest.fixture
def env_and_client(make_rough_params, client):
    return RoughEnvironment(make_rough_params(), client, seed=0), client


def test_grid_size_follows_track_and_cell_size(env_and_client, make_rough_params):
    env, _ = env_and_client
    params = make_rough_params()
    assert env.rows == round(params.track_length / params.cell_size) + 1
    assert env.cols == round(params.track_width / params.cell_size) + 1


def test_terrain_heights_stay_within_amplitude(env_and_client, make_rough_params):
    env, client = env_and_client
    params = make_rough_params()
    lower, upper = p.getAABB(env.ground, physicsClientId=client)
    # small margin: Bullet may pad the AABB of a concave shape
    assert lower[2] >= -params.amplitude - 0.01
    assert upper[2] <= params.amplitude + 0.01


def test_terrain_is_not_flat(env_and_client):
    # sampled beyond the start area (radius 0.5 m) and its transition ring (0.5 m)
    env, _ = env_and_client
    xs = np.linspace(1.1, 2.9, 15)
    heights = _height_profile(env, xs, [0.0])
    assert heights.max() - heights.min() > 0.02


# --- flat start area around start_pos (agreed 2026-12-02) ----------------------------
# Disc of radius starting_area_radius = buffer_space around start_pos at height 0, then a ring of
# width transition_distance blending into the terrain with smoothstep, untouched terrain beyond.

START_POSITIONS = [(0.0, 0.0), (1.5, -0.3), (-2.0, 0.4)]


@pytest.mark.parametrize("buffer_space", [0.5, 0.3])
def test_starting_area_radius_is_buffer_space(make_rough_params, client, buffer_space):
    env = RoughEnvironment(make_rough_params(buffer_space=buffer_space), client, seed=0)
    assert env.starting_area_radius == buffer_space


@pytest.mark.parametrize("start", START_POSITIONS)
def test_start_area_is_flat(make_rough_params, client, start):
    # the robot must start on level ground, otherwise it is tilted before it moves
    params = make_rough_params(start_pos=start)
    env = RoughEnvironment(params, client, seed=0)
    radius = params.buffer_space - params.cell_size  # inner disc, away from interpolation at the edge
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    points = [start] + [
        (start[0] + r * np.cos(a), start[1] + r * np.sin(a)) for r in (radius / 2, radius) for a in angles
    ]
    heights = [env.get_ground_level(x, y) for x, y in points]
    assert np.abs(heights).max() < 1e-3


@pytest.mark.parametrize("start", START_POSITIONS)
def test_flattening_depends_only_on_the_distance_from_the_start(make_rough_params, client, start):
    """flatten_starting_space on a terrain of ones: 0 inside the radius, 1 beyond the transition
    ring, in between a value in (0, 1) that grows with the distance from start_pos (smoothstep)."""
    params = make_rough_params(start_pos=start)
    env = RoughEnvironment(params, client, seed=0)
    X, Y = env.make_grid()
    flat = env.flatten_starting_space(np.ones_like(X), X, Y)
    r = np.hypot(X - start[0], Y - start[1])
    inner = env.starting_area_radius
    outer = inner + params.transition_distance

    assert np.all(flat[r <= inner] == 0.0)
    assert np.all(flat[r >= outer] == 1.0)
    ring = (r > inner + 1e-9) & (r < outer - 1e-9)
    assert ring.any()
    assert np.all((flat[ring] > 0.0) & (flat[ring] < 1.0))
    order = np.argsort(r[ring])
    assert np.all(np.diff(flat[ring][order]) >= -1e-12)  # non-decreasing with the distance
    t = (r[ring] - inner) / params.transition_distance
    np.testing.assert_allclose(flat[ring], t * t * (3 - 2 * t), atol=1e-12)


def test_flattening_keeps_the_terrain_beyond_the_ring(env_and_client, make_rough_params):
    # an arbitrary terrain stays unchanged far from the start and is scaled, not replaced, in the ring
    env, _ = env_and_client
    params = make_rough_params()
    X, Y = env.make_grid()
    terrain = np.sin(3 * X) * np.cos(2 * Y)
    flat = env.flatten_starting_space(terrain, X, Y)
    r = np.hypot(X - params.start_pos[0], Y - params.start_pos[1])
    far = r >= params.buffer_space + params.transition_distance
    np.testing.assert_array_equal(flat[far], terrain[far])
    ring = (r > params.buffer_space) & ~far
    assert np.all(np.abs(flat[ring]) <= np.abs(terrain[ring]) + 1e-12)


@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0), (-0.6, -0.8)])
def test_transition_from_start_area_has_no_step(env_and_client, make_rough_params, direction):
    # going outwards from the start in any direction, neighbouring samples never jump by more
    # than the steepest slope of the terrain
    env, _ = env_and_client
    params = make_rough_params()
    step = params.cell_size
    # up to 0.95 m: the whole flat disc and almost the whole ring, still inside the 2 m wide terrain
    distances = np.arange(0.0, 0.95 + 1e-9, step)
    profile = np.array([
        env.get_ground_level(params.start_pos[0] + d * direction[0], params.start_pos[1] + d * direction[1])
        for d in distances
    ])
    max_jump = np.abs(np.diff(profile)).max()
    assert max_jump <= np.tan(np.radians(env.max_slope_deg)) * step + 1e-6


def test_same_seed_gives_same_terrain(make_rough_params, two_clients):
    first, second = two_clients
    params = make_rough_params()
    xs, ys = np.linspace(-2.5, 2.5, 11), np.linspace(-0.9, 0.9, 5)
    a = _height_profile(RoughEnvironment(params, first, seed=3), xs, ys)
    b = _height_profile(RoughEnvironment(params, second, seed=3), xs, ys)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_terrain(make_rough_params, two_clients):
    first, second = two_clients
    params = make_rough_params()
    xs, ys = np.linspace(0.0, 2.5, 11), np.linspace(-0.9, 0.9, 5)
    a = _height_profile(RoughEnvironment(params, first, seed=3), xs, ys)
    b = _height_profile(RoughEnvironment(params, second, seed=4), xs, ys)
    assert not np.allclose(a, b)


def test_ground_level_ignores_a_body_above_the_point(env_and_client):
    # the robot will stand exactly where we ask for the ground height
    env, client = env_and_client
    x, y = 1.2, 0.3
    before = env.get_ground_level(x, y)
    shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.2, physicsClientId=client)
    p.createMultiBody(
        1.0, shape, basePosition=[x, y, before + 0.5], physicsClientId=client
    )
    assert env.get_ground_level(x, y) == pytest.approx(before, abs=1e-9)


def test_dropped_box_rests_at_reported_ground_level(env_and_client):
    # get_ground_level must agree with what the physics engine treats as the surface
    env, client = env_and_client
    x, y, half = 1.5, -0.2, 0.02
    ground = env.get_ground_level(x, y)
    shape = p.createCollisionShape(p.GEOM_SPHERE, radius=half, physicsClientId=client)
    ball = p.createMultiBody(
        0.1, shape, basePosition=[x, y, ground + 0.05], physicsClientId=client
    )
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    for _ in range(30):  # long enough to touch down, short enough not to roll away
        p.stepSimulation(physicsClientId=client)
    contacts = p.getContactPoints(ball, env.ground, physicsClientId=client)
    assert contacts, "the ball never touched the terrain"
    (bx, by, _), _ = p.getBasePositionAndOrientation(ball, physicsClientId=client)
    contact_z = min(c[6][2] for c in contacts)
    assert contact_z == pytest.approx(env.get_ground_level(bx, by), abs=5e-3)


def test_max_slope_is_reported(env_and_client):
    env, _ = env_and_client
    assert env.max_slope_deg is not None
    assert 0.0 < env.max_slope_deg < 90.0
