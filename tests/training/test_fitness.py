"""Tests for the fitness functions (training/fitness.py).

Contract (agreed 2026-11-27; 2026-12-10: the functions with the episode time (time, distance_and_time,
F1 distance_x_survival, F2 distance_plus_time) and FitnessParams.time_weight removed, user's decision):
- no function depends on how the episode ended: a fall (FALL, BODY_CONTACT), a wall contact and
  the time limit are scored the same way (a fall shortens `duration`, that is its only cost),
- `distance` (F0) = EpisodeMetrics.max_distance,
- `toes_total_path` = sum of EpisodeMetrics.toes_path_lengths over the four toes (fixed-trunk
  experiment; one value per toe since 2026-12-10); for the diagnostic series (2026-12-10) the path of
  one toe (`fr_toe_path`, `fl_toe_path`, `rr_toe_path`, `rl_toe_path`) and of the front (FR + FL) and
  rear (RR + RL) pair (`front_toes_path`, `rear_toes_path`),
- FitnessFunction (enum with text values, used in the YAML) and the FITNESS registry: every
  FitnessFunction has a function in FITNESS and every value is a str (a trailing comma would make
  it a tuple that the YAML name no longer matches),
- FitnessParams: goal_bonus, height_low, height_high, all with defaults; an unknown field fails.
- (2026-12-07) `distance_x_height` (DH) = max_distance * H, H = sum over the executed actions of
  s_t, divided by the PLANNED number of actions (number_of_steps), so actions after an early end
  count as 0. s_t = clip((height_t - height_low) / (height_high - height_low), 0, 1) when no body
  part other than the toes touches the ground in action t, else 0 (a contact zeroes that action
  only, it does not end anything). Being higher than height_high earns nothing more. The thresholds
  come from FitnessParams: height_low (default 0.13 m) and height_high (default 0.25 m), with
  0 <= height_low < height_high (equal thresholds would divide by zero); defaults keep the pickles
  of older runs, which have no such fields, loadable. Measured cases (doc
  claude/etap5_kara_wysokosci_0512.md): belly crawl 33 m at 0.126 m < crouch < low shuffle on the
  toes < walking upright.
- (2026-12-08) `velocity_x_height` (VH) = sum over the executed actions of s_t * v_t, divided by
  the PLANNED number of actions: the mean forward velocity of the episode counted only in actions
  with a good posture (same s_t as DH). v_t = EpisodeMetrics.forward_velocity_list[t] (the base's
  velocity along its own heading, mean over the action). No target velocity and no cap (user's
  decision 2026-12-08): the score is linear in the velocity. Backward motion counts negative, so a
  vibration back and forth scores 0. Posture and motion are coupled per action: velocity earned while
  low or in body contact counts 0, standing high later does not bring it back (unlike DH). The three
  lists must have the same length (zip strict).
- (2026-12-08) `radial_velocity_x_height` (VR) = VH with the radial velocity
  (EpisodeMetrics.radial_velocity_list: how fast the base moves away from the start, in any
  direction) in place of the forward velocity. Walking in a circle around the start, spinning in place
  and coming back score about 0; for an upright robot the score is the final distance / episode time.
- (2026-12-10) `goal_progress_x_height` (GP) = sum over the executed actions of s_t * p_t, divided by
  the PLANNED number of actions, plus goal_bonus * goals_reached. p_t = goal_progress_list[t], the
  decrease of the distance to the active goal per second (negative when moving away); s_t as in DH.
  The bonus is NOT gated by the posture (user's decision 2026-12-10, variant a): every reached goal
  counts. FitnessParams.goal_bonus defaults to 0 (old pickles and YAML files without it still load)
  and must lie in [0, 1]. GOAL_FITNESS = {GP}: the functions that need the goal task.
The functions are pure, so these tests need no simulator.
"""

import dataclasses
import math

import pytest

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics
from neat_walking_robot.training.fitness import (
    FITNESS,
    GOAL_FITNESS,
    FitnessFunction,
    FitnessParams,
    distance,
    distance_x_height,
    fl_toe_path,
    fr_toe_path,
    front_toes_path,
    goal_hold_x_height,
    goal_progress_x_height,
    posture_x_height,
    radial_velocity_x_height,
    rear_toes_path,
    rl_toe_path,
    rr_toe_path,
    toes_total_path,
    velocity_x_height,
)

T = 30.0  # episode length, as in the 2026-12-03 series
TOES = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
PARAMS = FitnessParams()
ALL_FUNCTIONS = [distance, toes_total_path, distance_x_height, velocity_x_height, radial_velocity_x_height]
STEPS = 10  # planned actions of the made-up episodes below
UPRIGHT = 0.30  # m, above height_high: s_t = 1
VELOCITY = 0.2  # m/s, default forward velocity of the made-up actions


def metrics(max_distance: float, duration: float = T, reason: EndReason = EndReason.TIME_LIMIT,
            toes_path_length: float = 0.0, episode_length: float = T, heights=None, contacts=None,
            steps: int = STEPS, velocities=None, radial=None, progress=None, goals_reached: int = 0,
            toes=None) -> EpisodeMetrics:
    """By default an upright robot without body contact, moving forward at VELOCITY, in every one of
    the `steps` actions; `toes_path_length` is the total, split evenly over the toes unless `toes`
    gives the path of every toe."""
    heights = [UPRIGHT] * steps if heights is None else list(heights)
    contacts = [False] * len(heights) if contacts is None else list(contacts)
    velocities = [VELOCITY] * len(heights) if velocities is None else list(velocities)
    radial = [VELOCITY] * len(heights) if radial is None else list(radial)
    progress = [VELOCITY] * len(heights) if progress is None else list(progress)
    toes = dict.fromkeys(TOES, toes_path_length / len(TOES)) if toes is None else dict(toes)
    return EpisodeMetrics(max_distance=max_distance, toes_path_lengths=toes,
                          duty_factor=dict.fromkeys(TOES, 0.6), touchdowns=dict.fromkeys(TOES, 10),
                          end_reason=reason, episode_length=episode_length, duration=duration,
                          number_of_steps=steps, body_contact_detection_list=contacts,
                          body_height_list=heights, forward_velocity_list=velocities,
                          radial_velocity_list=radial, goal_progress_list=progress,
                          goals_reached=goals_reached, goals=[(0.0, 0.0)] * (goals_reached + 1))


# --- shared: the end reason costs nothing ---------------------------------------------

@pytest.mark.parametrize("function", ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("reason", list(EndReason))
def test_no_function_depends_on_the_end_reason(function, reason):
    """Same numbers, different end reason: same score (there is no fall penalty any more)."""
    ended = metrics(1.7, duration=3.0, reason=reason, toes_path_length=12.5)
    reference = metrics(1.7, duration=3.0, reason=EndReason.TIME_LIMIT, toes_path_length=12.5)
    assert function(ended, PARAMS) == pytest.approx(function(reference, PARAMS))


# --- the older functions ----------------------------------------------------------------

def test_distance_is_the_max_distance_only():
    m = metrics(1.7, duration=4.0, toes_path_length=40.0)
    assert distance(m, PARAMS) == pytest.approx(1.7)


def test_toes_path_functions_read_their_own_toes():
    m = metrics(3.0, duration=4.0, toes={"FR_toe": 1.0, "FL_toe": 2.0, "RR_toe": 4.0, "RL_toe": 8.5})
    assert toes_total_path(m, PARAMS) == pytest.approx(15.5)
    assert [f(m, PARAMS) for f in (fr_toe_path, fl_toe_path, rr_toe_path, rl_toe_path)] == [1.0, 2.0, 4.0, 8.5]
    assert (front_toes_path(m, PARAMS), rear_toes_path(m, PARAMS)) == (3.0, 12.5)


# --- DH: distance weighted by the posture -------------------------------------------

LOW, HIGH = 0.13, 0.25  # the defaults


@pytest.mark.parametrize("height, expected_s", [
    (0.05, 0.0),            # lying
    (LOW, 0.0),             # at height_low: still nothing
    (0.16, 0.25),           # a quarter of the way up the ramp
    (0.19, 0.5),            # halfway
    (HIGH, 1.0),            # at height_high: full score
    (0.40, 1.0),            # higher (a jump) earns nothing more
])
def test_dh_ramp_of_the_height(height, expected_s):
    """Every action at the same height, no body contact: H = s(height)."""
    m = metrics(2.0, heights=[height] * STEPS)
    assert distance_x_height(m, PARAMS) == pytest.approx(2.0 * expected_s)


def test_dh_body_contact_zeroes_only_its_own_actions():
    """Upright all the time, body contact in 3 of 10 actions: H = 0.7 (the contact is not an end)."""
    contacts = [False, True, False, False, True, False, True, False, False, False]
    m = metrics(2.0, contacts=contacts)
    assert distance_x_height(m, PARAMS) == pytest.approx(2.0 * 0.7)


def test_dh_contact_in_every_action_scores_zero_however_high():
    m = metrics(5.0, contacts=[True] * STEPS)
    assert distance_x_height(m, PARAMS) == 0.0


def test_dh_upright_without_contact_is_the_distance():
    assert distance_x_height(metrics(3.3), PARAMS) == pytest.approx(3.3)


def test_dh_divides_by_the_planned_actions_not_by_the_ones_run():
    """Upright, then a fall (tilt) after 4 of 10 planned actions: the 6 missing actions count as 0."""
    m = metrics(2.0, heights=[UPRIGHT] * 4, steps=STEPS, duration=4.0, reason=EndReason.FALL)
    assert distance_x_height(m, PARAMS) == pytest.approx(2.0 * 0.4)


def test_dh_thresholds_come_from_the_params():
    """Hard-coded 0.13 / 0.25 would give the same score for every params."""
    m = metrics(1.0, heights=[0.20] * STEPS)
    assert distance_x_height(m, PARAMS) == pytest.approx((0.20 - LOW) / (HIGH - LOW))
    assert distance_x_height(m, FitnessParams(height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert distance_x_height(m, FitnessParams(height_low=0.20, height_high=0.40)) == 0.0


def test_dh_ignores_duration_and_toes_path():
    m1 = metrics(2.0, heights=[0.19] * STEPS, duration=30.0, toes_path_length=0.0)
    m2 = metrics(2.0, heights=[0.19] * STEPS, duration=3.0, toes_path_length=99.0)
    assert distance_x_height(m1, PARAMS) == pytest.approx(distance_x_height(m2, FitnessParams()))


def test_dh_ranks_the_measured_cases():
    """Numbers measured on 2026-12-05/07 (replays): the 33 m belly crawl, touching with the body in
    every other action at 0.126 m, must lose to every behaviour on the toes; walking upright wins."""
    crawl = metrics(33.0, heights=[0.126] * STEPS, contacts=[n % 2 == 0 for n in range(STEPS)])
    crouch = metrics(1.3, heights=[0.175] * STEPS)          # U_t18: lunge, then a crouch on the toes
    shuffle = metrics(5.1, heights=[0.145] * STEPS)         # PD25_t18_2: low shuffle on the toes
    walk = metrics(5.0, heights=[0.27] * STEPS)
    scores = [distance_x_height(m, PARAMS) for m in (crawl, crouch, shuffle, walk)]
    assert scores[0] == 0.0
    assert scores == sorted(scores)


# --- VH: forward velocity weighted by the posture of the same action (2026-12-08) -----------

def test_vh_upright_at_a_constant_velocity_is_that_velocity():
    m = metrics(9.9, velocities=[0.35] * STEPS)
    assert velocity_x_height(m, PARAMS) == pytest.approx(0.35)


def test_vh_is_the_mean_of_the_velocities_when_upright():
    v = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert velocity_x_height(metrics(1.0, velocities=v), PARAMS) == pytest.approx(0.45)


@pytest.mark.parametrize("height, expected_s", [
    (0.05, 0.0), (LOW, 0.0), (0.16, 0.25), (0.19, 0.5), (HIGH, 1.0), (0.40, 1.0),
])
def test_vh_ramp_of_the_height(height, expected_s):
    m = metrics(1.0, heights=[height] * STEPS, velocities=[0.4] * STEPS)
    assert velocity_x_height(m, PARAMS) == pytest.approx(0.4 * expected_s)


def test_vh_posture_is_coupled_with_the_velocity_of_the_same_action():
    """Fast and low (crawl) in the first half, standing high without motion in the second half:
    nothing counts. DH gives the same episode half of its distance, VH gives 0."""
    heights = [0.10] * 5 + [UPRIGHT] * 5
    velocities = [1.0] * 5 + [0.0] * 5
    m = metrics(5.0 / 60, heights=heights, velocities=velocities)
    assert velocity_x_height(m, PARAMS) == 0.0
    assert distance_x_height(m, PARAMS) > 0.0


def test_vh_body_contact_zeroes_only_its_own_actions():
    contacts = [False, True, False, False, True, False, True, False, False, False]
    m = metrics(1.0, contacts=contacts, velocities=[0.5] * STEPS)
    assert velocity_x_height(m, PARAMS) == pytest.approx(0.5 * 0.7)


def test_vh_backward_counts_negative_and_a_vibration_scores_zero():
    assert velocity_x_height(metrics(1.0, velocities=[-0.3] * STEPS), PARAMS) == pytest.approx(-0.3)
    vibration = [0.3, -0.3] * (STEPS // 2)
    assert velocity_x_height(metrics(0.05, velocities=vibration), PARAMS) == pytest.approx(0.0)


def test_vh_has_no_target_velocity_and_no_cap():
    """User's decision 2026-12-08: a fast jump counts in full, the score is linear in the velocity."""
    jump = [3.0] + [0.0] * (STEPS - 1)
    assert velocity_x_height(metrics(1.0, velocities=jump), PARAMS) == pytest.approx(0.3)
    slow, fast = (metrics(1.0, velocities=[v] * STEPS) for v in (1.0, 2.0))
    assert velocity_x_height(fast, PARAMS) == pytest.approx(2 * velocity_x_height(slow, PARAMS))


def test_vh_divides_by_the_planned_actions_not_by_the_ones_run():
    """Moving at 1 m/s upright, then a fall after 4 of 10 planned actions: the 6 missing count as 0."""
    m = metrics(1.0, heights=[UPRIGHT] * 4, velocities=[1.0] * 4, steps=STEPS, duration=4.0,
                reason=EndReason.FALL)
    assert velocity_x_height(m, PARAMS) == pytest.approx(0.4)


def test_vh_thresholds_come_from_the_params():
    m = metrics(1.0, heights=[0.20] * STEPS, velocities=[1.0] * STEPS)
    assert velocity_x_height(m, FitnessParams(height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert velocity_x_height(m, FitnessParams(height_low=0.20, height_high=0.40)) == 0.0


def test_vh_ignores_the_max_distance_duration_and_toes_path():
    m1 = metrics(0.0, duration=30.0, toes_path_length=0.0, velocities=[0.4] * STEPS)
    m2 = metrics(50.0, duration=3.0, toes_path_length=99.0, velocities=[0.4] * STEPS)
    assert velocity_x_height(m1, PARAMS) == pytest.approx(velocity_x_height(m2, FitnessParams()))


def test_vh_rejects_lists_of_different_lengths():
    """zip would cut the longer list silently and the score would be wrong."""
    m = metrics(1.0, velocities=[0.4] * (STEPS - 1))
    with pytest.raises(ValueError):
        velocity_x_height(m, PARAMS)


def test_vh_ranks_the_cases_from_the_design():
    """Doc claude/etap5_predkosc_chwilowa_0812.md, section 1: crawling (low, body contact), vibrating
    and standing score 0; walking upright scores above them, backward walking below."""
    crawl = metrics(5.0, heights=[0.126] * STEPS, contacts=[n % 2 == 0 for n in range(STEPS)],
                    velocities=[1.1] * STEPS)
    vibration = metrics(0.05, velocities=[0.3, -0.3] * (STEPS // 2))
    stand = metrics(0.0, velocities=[0.0] * STEPS)
    walk = metrics(1.0, velocities=[0.4] * STEPS)
    backward = metrics(1.0, velocities=[-0.4] * STEPS)
    assert [velocity_x_height(m, PARAMS) for m in (crawl, vibration, stand)] == pytest.approx([0.0] * 3)
    assert velocity_x_height(walk, PARAMS) > 0.0 > velocity_x_height(backward, PARAMS)


# --- VR: radial velocity weighted by the posture of the same action (2026-12-08) ------------

def test_vr_reads_the_radial_velocity_not_the_forward_one():
    """Spinning walker (replay 2026-12-08): fast along its own heading, but not away from the start."""
    m = metrics(0.8, velocities=[0.4] * STEPS, radial=[0.0] * STEPS)
    assert velocity_x_height(m, PARAMS) == pytest.approx(0.4)
    assert radial_velocity_x_height(m, PARAMS) == 0.0
    m = metrics(0.8, velocities=[0.0] * STEPS, radial=[0.3] * STEPS)
    assert radial_velocity_x_height(m, PARAMS) == pytest.approx(0.3)


def test_vr_is_the_mean_radial_velocity_when_upright():
    radial = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert radial_velocity_x_height(metrics(1.0, radial=radial), PARAMS) == pytest.approx(0.45)


@pytest.mark.parametrize("height, expected_s", [
    (0.05, 0.0), (LOW, 0.0), (0.16, 0.25), (0.19, 0.5), (HIGH, 1.0), (0.40, 1.0),
])
def test_vr_ramp_of_the_height(height, expected_s):
    m = metrics(1.0, heights=[height] * STEPS, radial=[0.4] * STEPS)
    assert radial_velocity_x_height(m, PARAMS) == pytest.approx(0.4 * expected_s)


def test_vr_posture_is_coupled_with_the_velocity_of_the_same_action():
    heights = [0.10] * 5 + [UPRIGHT] * 5
    m = metrics(1.0, heights=heights, radial=[1.0] * 5 + [0.0] * 5)
    assert radial_velocity_x_height(m, PARAMS) == 0.0


def test_vr_body_contact_zeroes_only_its_own_actions():
    contacts = [False, True, False, False, True, False, True, False, False, False]
    m = metrics(1.0, contacts=contacts, radial=[0.5] * STEPS)
    assert radial_velocity_x_height(m, PARAMS) == pytest.approx(0.5 * 0.7)


def test_vr_coming_back_cancels_going_away():
    """Out and back upright: the radial velocities add up to the final distance, 0."""
    m = metrics(1.0, radial=[0.5] * (STEPS // 2) + [-0.5] * (STEPS // 2))
    assert radial_velocity_x_height(m, PARAMS) == pytest.approx(0.0)


def test_vr_has_no_target_velocity_and_no_cap():
    slow, fast = (metrics(1.0, radial=[v] * STEPS) for v in (1.0, 2.0))
    assert radial_velocity_x_height(fast, PARAMS) == pytest.approx(2 * radial_velocity_x_height(slow, PARAMS))


def test_vr_divides_by_the_planned_actions_not_by_the_ones_run():
    m = metrics(1.0, heights=[UPRIGHT] * 4, radial=[1.0] * 4, steps=STEPS, duration=4.0, reason=EndReason.FALL)
    assert radial_velocity_x_height(m, PARAMS) == pytest.approx(0.4)


def test_vr_thresholds_come_from_the_params():
    m = metrics(1.0, heights=[0.20] * STEPS, radial=[1.0] * STEPS)
    assert radial_velocity_x_height(m, FitnessParams(height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert radial_velocity_x_height(m, FitnessParams(height_low=0.20, height_high=0.40)) == 0.0


def test_vr_rejects_lists_of_different_lengths():
    m = metrics(1.0, radial=[0.4] * (STEPS - 1))
    with pytest.raises(ValueError):
        radial_velocity_x_height(m, PARAMS)


# --- registry, YAML names, params -----------------------------------------------------

def test_registry_maps_every_fitness_function():
    assert FITNESS[FitnessFunction.DISTANCE] is distance
    assert FITNESS[FitnessFunction.TOES_PATH] is toes_total_path
    assert FITNESS[FitnessFunction.FR_TOE] is fr_toe_path
    assert FITNESS[FitnessFunction.FL_TOE] is fl_toe_path
    assert FITNESS[FitnessFunction.RR_TOE] is rr_toe_path
    assert FITNESS[FitnessFunction.RL_TOE] is rl_toe_path
    assert FITNESS[FitnessFunction.FRONT_TOES] is front_toes_path
    assert FITNESS[FitnessFunction.REAR_TOES] is rear_toes_path
    assert FITNESS[FitnessFunction.DH] is distance_x_height
    assert FITNESS[FitnessFunction.VH] is velocity_x_height
    assert FITNESS[FitnessFunction.VR] is radial_velocity_x_height
    assert FITNESS[FitnessFunction.GP] is goal_progress_x_height
    assert set(FITNESS) == set(FitnessFunction)
    assert GOAL_FITNESS == {FitnessFunction.GP, FitnessFunction.GOAL_HOLD}


@pytest.mark.parametrize("member", list(FitnessFunction), ids=lambda m: m.name)
def test_every_enum_value_is_a_string(member):
    """`NAME = "value",` (trailing comma) makes the value a tuple: the YAML name and old pickles break."""
    assert isinstance(member.value, str)


@pytest.mark.parametrize("value, member", [
    ("distance", "DISTANCE"),
    ("toes_path", "TOES_PATH"),
    ("FR_toe_path", "FR_TOE"),
    ("FL_toe_path", "FL_TOE"),
    ("RR_toe_path", "RR_TOE"),
    ("RL_toe_path", "RL_TOE"),
    ("front_toes_path", "FRONT_TOES"),
    ("rear_toes_path", "REAR_TOES"),
    ("distance_x_height", "DH"),
    ("velocity_x_height", "VH"),
    ("radial_velocity_x_height", "VR"),
    ("goal_progress_x_height", "GP"),
])
def test_yaml_names_of_the_fitness_functions(value, member):
    assert FitnessFunction(value) is FitnessFunction[member]


def test_fitness_params_fields_and_height_defaults():
    assert [f.name for f in dataclasses.fields(FitnessParams)] == ["goal_bonus", "height_low", "height_high", "posture_sigma", "hold_weight"]
    assert (PARAMS.height_low, PARAMS.height_high) == (LOW, HIGH)
    for removed in ("time_weight", "penalty"):
        with pytest.raises(TypeError):
            FitnessParams(**{removed: 1.0})


def test_fitness_params_of_an_older_run_load_with_the_height_defaults():
    """A pickle written before 2026-12-07 has only time_weight in its __dict__ (built here without
    the constructor, as pickle does): the defaults must fill in the new fields."""
    import pickle
    old = FitnessParams.__new__(FitnessParams)
    object.__setattr__(old, "__dict__", {"time_weight": 0.05})
    loaded = pickle.loads(pickle.dumps(old))
    assert (loaded.height_low, loaded.height_high) == (LOW, HIGH)
    assert loaded.goal_bonus == 0.0


@pytest.mark.parametrize("low, high", [
    (-0.01, 0.25),   # negative
    (0.30, 0.25),    # crossed
    (0.20, 0.20),    # equal: the ramp would divide by zero
])
def test_invalid_height_thresholds_are_rejected(low, high):
    with pytest.raises(ValueError):
        FitnessParams(height_low=low, height_high=high)


def test_height_low_zero_is_allowed():
    FitnessParams(height_low=0.0, height_high=0.25)


# --- GP: progress towards the goal with the posture gate, plus a bonus per goal (2026-12-10) ---

def test_goal_bonus_defaults_to_zero_and_lies_in_zero_one():
    assert PARAMS.goal_bonus == 0.0
    FitnessParams(goal_bonus=1.0)
    for bonus in (-0.01, 1.01):
        with pytest.raises(ValueError):
            FitnessParams(goal_bonus=bonus)


def test_gp_is_the_mean_goal_progress_over_the_planned_actions():
    # 4 of STEPS actions run, upright; the velocities are not what GP reads
    m = metrics(5.0, heights=[UPRIGHT] * 4, progress=[0.5, 0.5, -0.2, 0.2], velocities=[0.9] * 4, radial=[0.7] * 4)
    assert goal_progress_x_height(m, PARAMS) == pytest.approx(1.0 / STEPS)


def test_gp_adds_the_bonus_per_goal_and_gates_only_the_progress():
    """Variant (a): a goal reached while crawling still earns the bonus; low or touching actions earn no progress."""
    params = FitnessParams(goal_bonus=0.1)
    m = metrics(0.0, heights=[0.19, 0.05] + [UPRIGHT] * (STEPS - 2), contacts=[False, False, True] + [False] * (STEPS - 3),
                progress=[0.4] * STEPS, goals_reached=3)
    assert goal_progress_x_height(m, params) == pytest.approx((0.4 * 0.5 + 0.4 * (STEPS - 3)) / STEPS + 3 * 0.1)


# --- posture_x_height: standing stage of series E2 (2026-12-18) ---------------------------
# Contract: s_t as in DH; c_t = exp(-posture_error_list[t] / posture_sigma^2) (posture_error = sum over the joints
# of (q - q_rest)^2). posture_x_height = sum over the executed actions AFTER the kick (t >= kick_actions) of
# c_t * s_t, divided by the PLANNED actions after the kick (number_of_steps - kick_actions). 1 = the standing
# pose, upright, during the whole episode after the kick. FitnessParams.posture_sigma: default 0.5 rad, > 0.
# Not a goal function (no goal task needed).


def posture_metrics(errors, kick: int = 0, heights=None, contacts=None, steps: int = STEPS) -> EpisodeMetrics:
    heights = [UPRIGHT] * len(errors) if heights is None else heights
    return dataclasses.replace(metrics(0.0, heights=heights, contacts=contacts, steps=steps),
                               posture_error_list=list(errors), kick_actions=kick)


def test_posture_sigma_defaults_to_half_a_radian_and_must_be_positive():
    assert PARAMS.posture_sigma == 0.5
    for sigma in (0.0, -0.1):
        with pytest.raises(ValueError):
            FitnessParams(posture_sigma=sigma)


def test_standing_pose_upright_during_the_whole_episode_scores_one():
    assert posture_x_height(posture_metrics([0.0] * STEPS), PARAMS) == pytest.approx(1.0)


def test_posture_score_is_the_gaussian_of_the_error():
    # 12 joints 0.15 rad off: error 0.27 rad^2, exp(-0.27 / 0.25) = 0.34 (the table of 2026-12-18)
    assert posture_x_height(posture_metrics([12 * 0.15 ** 2] * STEPS), PARAMS) == pytest.approx(math.exp(-1.08))
    errors = [0.0, 0.1, 0.25, 1.0, 0.05, 0.0, 0.3, 0.2, 0.0, 0.4]
    expected = sum(math.exp(-e / 0.25) for e in errors) / STEPS
    assert posture_x_height(posture_metrics(errors), PARAMS) == pytest.approx(expected)


def test_sigma_comes_from_the_params():
    m = posture_metrics([1.0] * STEPS)
    assert posture_x_height(m, FitnessParams(posture_sigma=1.0)) == pytest.approx(math.exp(-1.0))
    assert posture_x_height(m, FitnessParams(posture_sigma=2.0)) == pytest.approx(math.exp(-0.25))


def test_actions_of_the_kick_do_not_count():
    # the kick takes 4 of 10 actions; its errors are huge, the 6 actions after it are perfect
    m = posture_metrics([9.0] * 4 + [0.0] * 6, kick=4, heights=[0.05] * 4 + [UPRIGHT] * 6,
                        contacts=[True] * 4 + [False] * 6)
    assert posture_x_height(m, PARAMS) == pytest.approx(1.0)


def test_divides_by_the_planned_actions_after_the_kick_so_a_fall_scores_less():
    # kick 4, 6 planned after it, only 3 run (a fall)
    m = posture_metrics([0.0] * 7, kick=4, heights=[UPRIGHT] * 7)
    assert posture_x_height(m, PARAMS) == pytest.approx(3 / 6)


def test_height_gate_and_body_contact_apply_per_action():
    m = posture_metrics([0.0] * STEPS, heights=[0.19, 0.05] + [UPRIGHT] * (STEPS - 2),
                        contacts=[False, False, True] + [False] * (STEPS - 3))
    assert posture_x_height(m, PARAMS) == pytest.approx((0.5 + (STEPS - 3)) / STEPS)


def test_posture_couples_the_error_and_the_gate_of_the_same_action():
    m = posture_metrics([0.0, 9.0] * (STEPS // 2), heights=[UPRIGHT, 0.0] * (STEPS // 2))
    assert posture_x_height(m, PARAMS) == pytest.approx(0.5)


def test_posture_rejects_lists_of_different_lengths():
    with pytest.raises(ValueError):
        posture_x_height(posture_metrics([0.0] * 5, heights=[UPRIGHT] * 6), PARAMS)


def test_posture_is_registered_and_needs_no_goal_task():
    assert FITNESS[FitnessFunction.POSTURE] is posture_x_height
    assert FitnessFunction("posture_x_height") == FitnessFunction.POSTURE
    assert FitnessFunction.POSTURE not in GOAL_FITNESS


# --- goal_hold_x_height: walking to the goals and standing at each (2026-12-21) ---------------------
# Contract: per executed action t, with s_t as in DH: WALKING -> p_t * s_t, HOLD_INSIDE -> hold_weight *
# exp(-posture_error_list[t] / posture_sigma^2) * s_t, HOLD_OUTSIDE -> 0; summed, divided by the PLANNED actions,
# plus goal_bonus * goals_reached. FitnessParams.hold_weight: default 1, >= 0. A goal function (needs the goal task).

from neat_walking_robot.training.episode_mechanics.goals import (
    HOLD_INSIDE,
    HOLD_OUTSIDE,
    WALKING,
)


def hold_metrics(phases, errors, progress, heights=None, contacts=None, goals_reached=0, steps=STEPS):
    m = metrics(0.0, heights=heights or [UPRIGHT] * len(phases), contacts=contacts, progress=progress,
                goals_reached=goals_reached, steps=steps)
    return dataclasses.replace(m, hold_phase_list=list(phases), posture_error_list=list(errors))


def test_hold_weight_defaults_to_one_and_is_not_negative():
    assert PARAMS.hold_weight == 1.0
    FitnessParams(hold_weight=0.0)
    with pytest.raises(ValueError):
        FitnessParams(hold_weight=-0.1)


def test_without_a_hold_it_is_goal_progress_x_height():
    params = FitnessParams(goal_bonus=0.1)
    m = hold_metrics([WALKING] * STEPS, [5.0] * STEPS, [0.4, -0.2] * (STEPS // 2),
                     heights=[0.19, UPRIGHT] * (STEPS // 2), goals_reached=2)
    assert goal_hold_x_height(m, params) == pytest.approx(goal_progress_x_height(m, params))


def test_holding_inside_scores_the_pose_and_outside_nothing():
    phases = [WALKING, WALKING, HOLD_INSIDE, HOLD_INSIDE, HOLD_OUTSIDE] + [WALKING] * 5
    errors = [9.0, 9.0, 0.0, 0.25, 0.0] + [9.0] * 5
    progress = [0.5, 0.5, 3.0, 3.0, 3.0] + [0.0] * 5  # progress during the hold does not count
    m = hold_metrics(phases, errors, progress)
    assert goal_hold_x_height(m, PARAMS) == pytest.approx((0.5 + 0.5 + 1.0 + math.exp(-1.0)) / STEPS)


def test_hold_weight_sigma_gate_and_bonus_come_from_the_params():
    phases = [HOLD_INSIDE] * STEPS
    m = hold_metrics(phases, [0.25] * STEPS, [0.0] * STEPS, heights=[0.19] + [UPRIGHT] * (STEPS - 1),
                     contacts=[False, True] + [False] * (STEPS - 2), goals_reached=3)
    params = FitnessParams(hold_weight=2.0, posture_sigma=1.0, goal_bonus=0.05)
    assert goal_hold_x_height(m, params) == pytest.approx(2.0 * math.exp(-0.25) * (0.5 + STEPS - 2) / STEPS + 0.15)


def test_goal_hold_divides_by_the_planned_actions():
    m = hold_metrics([HOLD_INSIDE] * 4, [0.0] * 4, [0.0] * 4)
    assert goal_hold_x_height(m, PARAMS) == pytest.approx(4 / STEPS)


def test_goal_hold_rejects_lists_of_different_lengths():
    with pytest.raises(ValueError):
        goal_hold_x_height(hold_metrics([WALKING] * 3, [0.0] * 4, [0.0] * 4), PARAMS)
