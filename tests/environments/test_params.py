"""Validation of environment parameter dataclasses.

Invalid parameters must fail at construction time (fail fast), so a broken
experiment never starts.
"""

import dataclasses

import pytest

from neat_walking_robot.environments.base import BaseEnvironmentData

# --- BaseEnvironmentData -----------------------------------------------------


def test_typical_params_are_accepted(make_base_params):
    params = make_base_params()
    assert params.track_length == 6.0


def test_params_are_immutable(make_base_params):
    params = make_base_params()
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.track_length = 10.0


@pytest.mark.parametrize(
    "field",
    [
        "track_length",
        "track_width",
        "wall_height",
        "wall_thickness",
        "ground_thickness",
        "friction",
    ],
)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_non_positive_dimensions_are_rejected(make_base_params, field, value):
    with pytest.raises(ValueError):
        make_base_params(**{field: value})


# --- start_pos (agreed 2026-12-02) ---------------------------------------------------
# The arena spans x in [-track_length / 2, track_length / 2] and y in [-track_width / 2, track_width / 2]
# (centred at the origin). The start must keep buffer_space from every wall, so for BASE_PARAMS
# (6 x 2 m, buffer 0.5 m) the allowed start is |x| <= 2.5 and |y| <= 0.5.


def test_start_defaults_to_the_centre(make_base_params):
    assert tuple(make_base_params().start_pos) == (0, 0)


def test_old_track_fields_are_gone():
    fields = {f.name for f in dataclasses.fields(BaseEnvironmentData)}
    assert "start_distance" not in fields and "end_distance" not in fields


@pytest.mark.parametrize("start", [(2.4, 0.0), (-2.4, 0.0), (0.0, 0.4), (0.0, -0.4), (2.4, -0.4)])
def test_start_inside_the_arena_is_accepted(make_base_params, start):
    assert tuple(make_base_params(start_pos=start).start_pos) == start


@pytest.mark.parametrize(
    "start",
    [
        (2.6, 0.0), (-2.6, 0.0),  # closer than buffer_space to the front / back wall
        (0.0, 0.6), (0.0, -0.6),  # closer than buffer_space to a side wall
        (3.5, 0.0), (-3.5, 0.0),  # behind the front / back wall
        (5.0, 0.0), (0.0, 1.2),   # inside the old (full-length) range, but outside the arena
    ],
)
def test_start_outside_the_arena_is_rejected(make_base_params, start):
    with pytest.raises(ValueError):
        make_base_params(start_pos=start)


def test_start_range_follows_buffer_space(make_base_params):
    # with buffer_space 1.0 the allowed |x| shrinks to 3 - 1 = 2 (track 4 m wide, so y = 0 is far from the limit)
    make_base_params(start_pos=(1.9, 0.0), buffer_space=1.0, track_width=4.0)
    with pytest.raises(ValueError):
        make_base_params(start_pos=(2.1, 0.0), buffer_space=1.0, track_width=4.0)


# --- RoughEnvironmentData -----------------------------------------------------


def test_typical_rough_params_are_accepted(make_rough_params):
    params = make_rough_params()
    assert params.amplitude == 0.1


def test_rough_params_keep_base_validation(make_rough_params):
    # checks that RoughEnvironmentData.__post_init__ calls super().__post_init__()
    with pytest.raises(ValueError):
        make_rough_params(track_length=-1.0)


def test_grid_that_does_not_fit_the_track_is_rejected(make_rough_params):
    # 6.0 / 0.07 is not an integer, so the terrain would not cover the track
    with pytest.raises(ValueError):
        make_rough_params(cell_size=0.07)


def test_wavelength_shorter_than_four_cells_is_rejected(make_rough_params):
    with pytest.raises(ValueError):
        make_rough_params(cell_size=0.05, wavelength_range=(0.1, 2.0))


def test_terrain_deeper_than_lowest_ground_point_is_rejected(make_rough_params):
    with pytest.raises(ValueError):
        make_rough_params(amplitude=0.2, lowest_ground_point=-0.15)


@pytest.mark.parametrize(
    "overrides",
    [
        {"cell_size": 0.0},
        {"amplitude": 0.0},
        {"amplitude": -0.1},
        {"n_waves": 0},
        {"transition_distance": -0.5},
        {"wavelength_range": (2.0, 0.5)},
    ],
    ids=[
        "zero_cell",
        "zero_amplitude",
        "negative_amplitude",
        "no_waves",
        "negative_transition",
        "reversed_range",
    ],
)
def test_invalid_terrain_params_are_rejected(make_rough_params, overrides):
    with pytest.raises(ValueError):
        make_rough_params(**overrides)
