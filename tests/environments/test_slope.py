"""Crater geometry and parameters specific to the slope environment (c), rebuilt 2026-12-12.

Layout: a square crater centred at the origin of a square arena. Flat floor at z = 0 for
max(|x|, |y|) <= buffer_space, four walls rising at `incline` over the horizontal distance
`slope_range`, flat rim at h = slope_range * tan(incline) out to the arena walls:

    z(x, y) = tan(incline) * clip(max(|x|, |y|) - buffer_space, 0, slope_range)

The ground is a compound of 9 boxes; each slope box spans the full crater width, so in the
corner squares two slopes overlap and their union gives the mitred corner (max of two planes).
Design: project doc claude/srodowisko_krater_projekt_1212.md.
"""

import math

import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.environments.slope import SlopeEnvironment

# Ray casts against a rotated box are accurate to about 1 mm (measured: up to 0.9 mm
# on a plain 10 deg ramp). A real construction error (gap, step, wrong sign) is
# centimetres, so 2 mm still catches it.
RAY_TOL = 2e-3

# A crater with a narrow floor and long walls, so that slopes and corners cover most
# of the arena: floor half side 0.5 m, slope 3 m, rim from 3.5 m to the walls at 5 m.
CRATER = {"buffer_space": 0.5, "slope_range": 3.0, "wall_height": 2.5}


def _rise(params) -> float:
    return math.tan(math.radians(params.incline)) * params.slope_range


def _analytic(params, x, y):
    alpha = math.radians(params.incline)
    d = np.maximum(np.abs(x), np.abs(y)) - params.buffer_space
    return math.tan(alpha) * np.clip(d, 0.0, params.slope_range)


def _rays(client: int, points):
    """(height, hit body) of the topmost surface below each (x, y), rays cast downwards."""
    hits = p.rayTestBatch(
        [[x, y, 10.0] for x, y in points],
        [[x, y, -10.0] for x, y in points],
        physicsClientId=client,
    )
    return np.array([hit[3][2] for hit in hits]), [hit[0] for hit in hits]


def _grid(params, n: int = 81):
    half = params.track_length / 2 - 0.01
    g = np.linspace(-half, half, n)
    # add points next to the edges of the floor and of the rim. Not exactly on them: a ray cast
    # exactly along the seam of two boxes can miss both (measured 2026-12-12: misses at y = b,
    # hits 1e-6 m away, a 2 cm sphere dropped on the seam rests on the surface).
    b, s = params.buffer_space, params.slope_range
    edges = [e * k for e in (b, b + s) for k in (-1, 1)]
    extra = [v + d for v in edges for d in (-0.01, -1e-5, 1e-5, 0.01)]
    g = np.unique(np.concatenate([g, extra]))
    return [(x, y) for x in g for y in g]


@pytest.fixture
def crater(make_slope_params, client):
    def factory(**overrides):
        params = make_slope_params(**{**CRATER, **overrides})
        return SlopeEnvironment(params, client, seed=0), params, client

    return factory


# --- Parameters ------------------------------------------------------------------


@pytest.mark.parametrize("incline", [-1.0, 31.0])
def test_incline_outside_allowed_range_is_rejected(make_slope_params, incline):
    with pytest.raises(ValueError):
        make_slope_params(incline=incline)


@pytest.mark.parametrize("incline", [0.0, 30.0])
def test_incline_at_the_ends_of_the_range_is_accepted(make_slope_params, incline):
    make_slope_params(incline=incline)


def test_slope_params_keep_base_validation(make_slope_params):
    with pytest.raises(ValueError):
        make_slope_params(wall_thickness=0.0)


def test_non_square_arena_is_rejected(make_slope_params):
    params = make_slope_params()
    with pytest.raises(ValueError):
        make_slope_params(track_width=params.track_length + 1.0)


@pytest.mark.parametrize("slope_range", [0.0, -1.0])
def test_non_positive_slope_range_is_rejected(make_slope_params, slope_range):
    with pytest.raises(ValueError):
        make_slope_params(slope_range=slope_range)


def test_crater_reaching_the_walls_is_rejected(make_slope_params):
    # flat ground must remain around the crater: buffer_space + slope_range < track_length / 2
    # low incline and tall walls, so that only the size of the crater can be the reason
    params = make_slope_params(**CRATER, incline=5.0)
    with pytest.raises(ValueError):
        make_slope_params(
            **{
                **CRATER,
                "wall_height": 10.0,
                "slope_range": params.track_length / 2 - params.buffer_space,
            },
            incline=5.0,
        )


def test_crater_just_inside_the_walls_is_accepted(make_slope_params):
    params = make_slope_params(**CRATER, incline=5.0)
    make_slope_params(
        **{
            **CRATER,
            "wall_height": 10.0,
            "slope_range": params.track_length / 2 - params.buffer_space - 0.01,
        },
        incline=5.0,
    )


def test_walls_lower_than_the_rim_are_rejected(make_slope_params):
    params = make_slope_params(incline=30.0, slope_range=3.0, buffer_space=0.5, wall_height=2.5)
    assert _rise(params) > 1.7  # tan(30) * 3 = 1.73 m
    with pytest.raises(ValueError):
        make_slope_params(incline=30.0, slope_range=3.0, buffer_space=0.5, wall_height=1.7)


def test_walls_taller_than_the_rim_are_accepted(make_slope_params):
    params = make_slope_params(incline=30.0, slope_range=3.0, buffer_space=0.5, wall_height=1.75)
    assert params.wall_height > _rise(params)


@pytest.mark.parametrize("offset", [(1, 0), (0, -1), (-1, 1)])
def test_start_outside_the_floor_is_rejected(make_slope_params, offset):
    # small floor in a large arena: the start is still far from the walls (base validation passes)
    params = make_slope_params(**CRATER)
    b = params.buffer_space
    start = (offset[0] * (b + 0.01), offset[1] * (b + 0.01))
    with pytest.raises(ValueError):
        make_slope_params(**CRATER, start_pos=start)


def test_start_on_the_edge_of_the_floor_is_accepted(make_slope_params):
    params = make_slope_params(**CRATER)
    b = params.buffer_space
    make_slope_params(**CRATER, start_pos=(b, -b))


# --- Geometry: analytic ground level -----------------------------------------------


def test_floor_is_level_at_zero(crater):
    env, params, _ = crater()
    b = params.buffer_space
    for x in np.linspace(-b, b, 5):
        for y in np.linspace(-b, b, 5):
            assert env.get_ground_level(x, y) == pytest.approx(0.0, abs=1e-12)


def test_rim_height_matches_incline(crater):
    env, params, _ = crater(incline=20.0)
    edge = params.buffer_space + params.slope_range
    half = params.track_length / 2
    for x, y in [(edge, 0.0), (-half + 0.01, 0.3), (0.2, half - 0.01), (edge + 0.5, -edge - 0.5)]:
        assert env.get_ground_level(x, y) == pytest.approx(_rise(params), abs=1e-12)


def test_ground_level_follows_chebyshev_distance(crater):
    # square contour lines: points with the same max(|x|, |y|) have the same height
    env, params, _ = crater(incline=20.0)
    d = params.buffer_space + 0.4 * params.slope_range
    heights = [env.get_ground_level(x, y) for x, y in [(d, 0), (0, -d), (-d, 0.3), (d, d), (-0.7, d)]]
    assert heights == pytest.approx([heights[0]] * len(heights))
    assert heights[0] == pytest.approx(math.tan(math.radians(20.0)) * 0.4 * params.slope_range)


# --- Geometry: physical surface (rays) -----------------------------------------------


@pytest.mark.parametrize("incline", [0.0, 10.0, 25.0, 30.0])
def test_ground_level_matches_physical_surface(crater, incline):
    # get_ground_level must agree with the surface the robot will actually stand on,
    # everywhere in the arena: floor, slopes, mitred corners and rim
    env, params, client = crater(incline=incline)
    points = _grid(params)
    z, bodies = _rays(client, points)
    assert all(body == env.ground for body in bodies), "a ray missed the ground: hole in the surface"
    analytic = np.array([env.get_ground_level(x, y) for x, y in points])
    np.testing.assert_allclose(z, analytic, atol=RAY_TOL)


@pytest.mark.parametrize("incline", [10.0, 25.0])
def test_corners_follow_the_diagonal(crater, incline):
    # along a diagonal max(|x|, |y|) = u, so the surface rises by tan(incline) per metre of u
    env, params, client = crater(incline=incline)
    b, s = params.buffer_space, params.slope_range
    u = np.linspace(b + 0.05, b + s - 0.05, 40)
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        z, bodies = _rays(client, [(sx * v, sy * v) for v in u])
        assert all(body == env.ground for body in bodies)
        gradient = np.polyfit(u, z, 1)[0]
        assert math.degrees(math.atan(gradient)) == pytest.approx(incline, abs=0.05)


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_every_slope_rises_outwards_at_the_incline(crater, direction):
    # measured on the physical surface: catches a slope rotated the wrong way or about the wrong axis
    _env, params, client = crater(incline=20.0)
    b, s = params.buffer_space, params.slope_range
    r = np.linspace(b + 0.2, b + s - 0.2, 20)
    z, _ = _rays(client, [(direction[0] * v, direction[1] * v) for v in r])
    measured = math.degrees(math.atan(np.polyfit(r, z, 1)[0]))
    assert measured == pytest.approx(20.0, abs=0.05)


@pytest.mark.parametrize("incline", [10.0, 30.0])
def test_surface_has_no_step(crater, incline):
    # between neighbouring samples the surface may rise at most by the slope gradient;
    # checked along both axes, off-axis lines through the corner squares and both diagonals
    env, params, client = crater(incline=incline)
    half = params.track_length / 2 - 0.01
    b, s = params.buffer_space, params.slope_range
    step = 0.005
    t = np.arange(-half, half, step)
    lines = {
        "x axis": [(v, 0.0) for v in t],
        "y axis": [(0.0, v) for v in t],
        "x through corners": [(v, b + 0.7 * s) for v in t],
        "y through corners": [(-(b + 0.3 * s), v) for v in t],
        "diagonal": [(v, v) for v in t],
        "anti-diagonal": [(v, -v) for v in t],
    }
    limit = math.tan(math.radians(incline)) * step + RAY_TOL
    for name, points in lines.items():
        z, bodies = _rays(client, points)
        assert all(body == env.ground for body in bodies), f"hole along {name}"
        assert np.abs(np.diff(z)).max() <= limit, f"step along {name}"


def test_surface_is_symmetric(crater):
    # the crater has the symmetry of a square: mirror in x, in y and in the diagonal
    _env, params, client = crater(incline=20.0)
    rng = np.random.default_rng(0)
    half = params.track_length / 2 - 0.01
    pts = rng.uniform(-half, half, size=(200, 2))
    z, _ = _rays(client, [tuple(q) for q in pts])
    for transform in ([-1, 1], [1, -1]):
        mirrored, _ = _rays(client, [tuple(q * transform) for q in pts])
        np.testing.assert_allclose(mirrored, z, atol=RAY_TOL)
    swapped, _ = _rays(client, [(q[1], q[0]) for q in pts])
    np.testing.assert_allclose(swapped, z, atol=RAY_TOL)


def test_ground_covers_the_arena_up_to_the_rim(crater):
    env, params, client = crater(incline=20.0)
    lower, upper = p.getAABB(env.ground, physicsClientId=client)
    half = params.track_length / 2
    assert lower[0] == pytest.approx(-half, abs=1e-3) and upper[0] == pytest.approx(half, abs=1e-3)
    assert lower[1] == pytest.approx(-half, abs=1e-3) and upper[1] == pytest.approx(half, abs=1e-3)
    assert upper[2] == pytest.approx(_rise(params), abs=1e-3)


def test_robot_starts_on_the_floor(crater):
    env, _params, _ = crater(start_pos=(0.3, -0.4))
    assert env.get_starting_pos() == pytest.approx([0.3, -0.4, 0.0])
