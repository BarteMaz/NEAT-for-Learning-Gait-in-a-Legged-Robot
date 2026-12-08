"""Tests for the fitness functions (training/fitness.py).

Contract (agreed 2026-11-27, changed 2026-12-03: no fall penalty, F1 and F2 added, FitnessParams
holds only time_weight):
- no function depends on how the episode ended: a fall (FALL, BODY_CONTACT), a wall contact and
  the time limit are scored the same way (a fall shortens `duration`, that is its only cost),
- `distance` (F0) = EpisodeMetrics.max_distance,
- `toes_total_path` = EpisodeMetrics.toes_path_length (fixed-trunk experiment),
- `episode_time` = EpisodeMetrics.duration,
- `distance_and_time` = max_distance + duration,
- `distance_x_survival` (F1) = max_distance * duration / episode_length: the distance
  weighted by the fraction of the episode survived; equal to the distance when the robot lasts the
  whole episode, 0 when it does not move or falls at once,
- `distance_plus_time` (F2) = max_distance + time_weight * duration, time_weight read
  from FitnessParams (in the YAML of the 2026-12-03 series: 0.05 m/s),
- FitnessFunction (enum with text values, used in the YAML) and the FITNESS registry: every
  FitnessFunction has a function in FITNESS and every value is a str (a trailing comma would make
  it a tuple that the YAML name no longer matches),
- FitnessParams has the single field time_weight >= 0 (goal_bonus and penalty were removed).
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
The functions are pure, so these tests need no simulator.
"""

import dataclasses

import pytest

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics
from neat_walking_robot.training.fitness import (
    FITNESS,
    FitnessFunction,
    FitnessParams,
    distance,
    distance_and_time,
    distance_plus_time,
    distance_x_height,
    distance_x_survival,
    episode_time,
    radial_velocity_x_height,
    toes_total_path,
    velocity_x_height,
)

T = 30.0  # episode length, as in the 2026-12-03 series
TOES = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
WEIGHT = 0.05
PARAMS = FitnessParams(time_weight=WEIGHT)
ALL_FUNCTIONS = [distance, toes_total_path, episode_time, distance_and_time, distance_x_survival, distance_plus_time,
                 distance_x_height, velocity_x_height, radial_velocity_x_height]
STEPS = 10  # planned actions of the made-up episodes below
UPRIGHT = 0.30  # m, above height_high: s_t = 1
VELOCITY = 0.2  # m/s, default forward velocity of the made-up actions


def metrics(max_distance: float, duration: float = T, reason: EndReason = EndReason.TIME_LIMIT,
            toes_path_length: float = 0.0, episode_length: float = T, heights=None, contacts=None,
            steps: int = STEPS, velocities=None, radial=None) -> EpisodeMetrics:
    """By default an upright robot without body contact, moving forward at VELOCITY, in every one of
    the `steps` actions."""
    heights = [UPRIGHT] * steps if heights is None else list(heights)
    contacts = [False] * len(heights) if contacts is None else list(contacts)
    velocities = [VELOCITY] * len(heights) if velocities is None else list(velocities)
    radial = [VELOCITY] * len(heights) if radial is None else list(radial)
    return EpisodeMetrics(max_distance=max_distance, toes_path_length=toes_path_length,
                          duty_factor=dict.fromkeys(TOES, 0.6), touchdowns=dict.fromkeys(TOES, 10),
                          end_reason=reason, episode_length=episode_length, duration=duration,
                          number_of_steps=steps, body_contact_detection_list=contacts,
                          body_height_list=heights, forward_velocity_list=velocities,
                          radial_velocity_list=radial)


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
    assert distance(m, FitnessParams(time_weight=3.0)) == pytest.approx(1.7)


def test_toes_total_path_is_the_toes_path_only():
    m = metrics(3.0, duration=4.0, toes_path_length=12.5)
    assert toes_total_path(m, PARAMS) == pytest.approx(12.5)


def test_episode_time_is_the_duration_only():
    m = metrics(9.0, duration=4.0, toes_path_length=40.0)
    assert episode_time(m, PARAMS) == pytest.approx(4.0)


def test_distance_and_time_is_the_plain_sum():
    """1 m and 1 s weigh the same, independent of time_weight (that is F2's job)."""
    m = metrics(1.7, duration=3.0, toes_path_length=40.0)
    assert distance_and_time(m, PARAMS) == pytest.approx(4.7)
    assert distance_and_time(m, FitnessParams(time_weight=3.0)) == pytest.approx(4.7)


# --- F1: distance weighted by survival -------------------------------------------------

@pytest.mark.parametrize("d, duration, expected", [
    (6.0, 30.0, 6.0),      # whole episode: the distance itself
    (6.0, 15.0, 3.0),      # half the episode: half the distance
    (3.0, 10.0, 1.0),      # 3 m, then a fall after 10 s
    (0.8, 0.6, 0.016),     # a lunge forward and a fall
    (0.0, 30.0, 0.0),      # standing still for the whole episode
])
def test_fitness_1_values(d, duration, expected):
    assert distance_x_survival(metrics(d, duration=duration), PARAMS) == pytest.approx(expected)


def test_fitness_1_divides_by_the_episode_length_from_the_metrics():
    """Not a hard-coded 30 s: a 20 s episode lasted to the end scores the full distance."""
    assert distance_x_survival(metrics(4.0, duration=20.0, episode_length=20.0), PARAMS) == pytest.approx(4.0)
    assert distance_x_survival(metrics(4.0, duration=10.0, episode_length=20.0), PARAMS) == pytest.approx(2.0)


def test_fitness_1_ignores_toes_path_and_time_weight():
    m = metrics(2.0, duration=15.0, toes_path_length=99.0)
    assert distance_x_survival(m, PARAMS) == pytest.approx(distance_x_survival(m, FitnessParams(time_weight=7.0)))
    assert distance_x_survival(m, PARAMS) == pytest.approx(1.0)


def test_fitness_1_is_a_product_not_a_sum():
    """Doubling the distance or the duration doubles the score (relative trade-off)."""
    base = distance_x_survival(metrics(1.0, duration=5.0), PARAMS)
    assert distance_x_survival(metrics(2.0, duration=5.0), PARAMS) == pytest.approx(2 * base)
    assert distance_x_survival(metrics(1.0, duration=10.0), PARAMS) == pytest.approx(2 * base)


def test_fitness_1_ranks_the_cases_from_the_design():
    """Table of 2026-12-03: lunge < crouch < walk 3 m and fall < slow walk < walk."""
    lunge = distance_x_survival(metrics(0.8, duration=0.6), PARAMS)
    crouch = distance_x_survival(metrics(0.18, duration=30.0), PARAMS)
    short_walk = distance_x_survival(metrics(3.0, duration=10.0), PARAMS)
    slow_walk = distance_x_survival(metrics(6.0, duration=30.0), PARAMS)
    walk = distance_x_survival(metrics(15.0, duration=30.0), PARAMS)
    assert lunge < crouch < short_walk < slow_walk < walk


# --- F2: distance plus weighted time --------------------------------------------------

@pytest.mark.parametrize("d, duration, expected", [
    (0.18, 30.0, 1.68),    # crouch: 30 s are worth 1.5 m
    (0.8, 0.6, 0.83),      # lunge and fall
    (3.0, 10.0, 3.5),      # 3 m, fall after 10 s
    (15.0, 30.0, 16.5),    # walk at 0.5 m/s
])
def test_fitness_2_values(d, duration, expected):
    assert distance_plus_time(metrics(d, duration=duration), PARAMS) == pytest.approx(expected)


def test_fitness_2_time_weight_comes_from_the_params():
    """A hard-coded 0.05 would give the same score for both weights."""
    m = metrics(2.0, duration=10.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.2)) == pytest.approx(4.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.2)) - distance_plus_time(m, PARAMS) == pytest.approx(1.5)


def test_fitness_2_with_zero_weight_is_the_distance_and_with_weight_one_the_old_sum():
    m = metrics(1.7, duration=3.0, toes_path_length=40.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.0)) == pytest.approx(distance(m, PARAMS))
    assert distance_plus_time(m, FitnessParams(time_weight=1.0)) == pytest.approx(distance_and_time(m, PARAMS))


def test_fitness_2_ignores_the_toes_path_and_the_episode_length():
    """Absolute trade-off: time_weight * duration, not a fraction of the episode."""
    m1 = metrics(2.0, duration=10.0, toes_path_length=0.0, episode_length=30.0)
    m2 = metrics(2.0, duration=10.0, toes_path_length=99.0, episode_length=20.0)
    assert distance_plus_time(m1, PARAMS) == pytest.approx(distance_plus_time(m2, PARAMS)) == pytest.approx(2.5)


def test_fitness_2_ranks_the_cases_from_the_design():
    lunge = distance_plus_time(metrics(0.8, duration=0.6), PARAMS)
    crouch = distance_plus_time(metrics(0.18, duration=30.0), PARAMS)
    short_walk = distance_plus_time(metrics(3.0, duration=10.0), PARAMS)
    walk = distance_plus_time(metrics(15.0, duration=30.0), PARAMS)
    assert lunge < crouch < short_walk < walk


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
    assert distance_x_height(m, FitnessParams(time_weight=0.05, height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert distance_x_height(m, FitnessParams(time_weight=0.05, height_low=0.20, height_high=0.40)) == 0.0


def test_dh_ignores_time_weight_duration_and_toes_path():
    m1 = metrics(2.0, heights=[0.19] * STEPS, duration=30.0, toes_path_length=0.0)
    m2 = metrics(2.0, heights=[0.19] * STEPS, duration=3.0, toes_path_length=99.0)
    assert distance_x_height(m1, PARAMS) == pytest.approx(distance_x_height(m2, FitnessParams(time_weight=4.0)))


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
    assert velocity_x_height(m, FitnessParams(time_weight=0.05, height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert velocity_x_height(m, FitnessParams(time_weight=0.05, height_low=0.20, height_high=0.40)) == 0.0


def test_vh_ignores_the_max_distance_duration_toes_path_and_time_weight():
    m1 = metrics(0.0, duration=30.0, toes_path_length=0.0, velocities=[0.4] * STEPS)
    m2 = metrics(50.0, duration=3.0, toes_path_length=99.0, velocities=[0.4] * STEPS)
    assert velocity_x_height(m1, PARAMS) == pytest.approx(velocity_x_height(m2, FitnessParams(time_weight=4.0)))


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
    assert radial_velocity_x_height(m, FitnessParams(time_weight=0.05, height_low=0.10, height_high=0.30)) == \
        pytest.approx(0.5)
    assert radial_velocity_x_height(m, FitnessParams(time_weight=0.05, height_low=0.20, height_high=0.40)) == 0.0


def test_vr_rejects_lists_of_different_lengths():
    m = metrics(1.0, radial=[0.4] * (STEPS - 1))
    with pytest.raises(ValueError):
        radial_velocity_x_height(m, PARAMS)


# --- registry, YAML names, params -----------------------------------------------------

def test_registry_maps_every_fitness_function():
    assert FITNESS[FitnessFunction.DISTANCE] is distance
    assert FITNESS[FitnessFunction.TOES_PATH] is toes_total_path
    assert FITNESS[FitnessFunction.TIME] is episode_time
    assert FITNESS[FitnessFunction.DISTANCE_AND_TIME] is distance_and_time
    assert FITNESS[FitnessFunction.F1] is distance_x_survival
    assert FITNESS[FitnessFunction.F2] is distance_plus_time
    assert FITNESS[FitnessFunction.DH] is distance_x_height
    assert FITNESS[FitnessFunction.VH] is velocity_x_height
    assert FITNESS[FitnessFunction.VR] is radial_velocity_x_height
    assert set(FITNESS) == set(FitnessFunction)


@pytest.mark.parametrize("member", list(FitnessFunction), ids=lambda m: m.name)
def test_every_enum_value_is_a_string(member):
    """`NAME = "value",` (trailing comma) makes the value a tuple: the YAML name and old pickles break."""
    assert isinstance(member.value, str)


@pytest.mark.parametrize("value, member", [
    ("distance", "DISTANCE"),
    ("toes_path", "TOES_PATH"),
    ("time", "TIME"),
    ("distance_and_time", "DISTANCE_AND_TIME"),   # name used by the pickles of the 2026-12-02 runs
    ("distance_x_survival", "F1"),
    ("distance_plus_time", "F2"),
    ("distance_x_height", "DH"),
    ("velocity_x_height", "VH"),
    ("radial_velocity_x_height", "VR"),
])
def test_yaml_names_of_the_fitness_functions(value, member):
    assert FitnessFunction(value) is FitnessFunction[member]


def test_fitness_params_fields_and_height_defaults():
    assert [f.name for f in dataclasses.fields(FitnessParams)] == ["time_weight", "height_low", "height_high"]
    assert (PARAMS.height_low, PARAMS.height_high) == (LOW, HIGH)
    with pytest.raises(TypeError):
        FitnessParams(time_weight=0.05, penalty=1.0)


def test_fitness_params_of_an_older_run_load_with_the_height_defaults():
    """A pickle written before 2026-12-07 has only time_weight in its __dict__ (built here without
    the constructor, as pickle does): the defaults must fill in the new fields."""
    import pickle
    old = FitnessParams.__new__(FitnessParams)
    object.__setattr__(old, "__dict__", {"time_weight": 0.05})
    loaded = pickle.loads(pickle.dumps(old))
    assert (loaded.time_weight, loaded.height_low, loaded.height_high) == (0.05, LOW, HIGH)


@pytest.mark.parametrize("low, high", [
    (-0.01, 0.25),   # negative
    (0.30, 0.25),    # crossed
    (0.20, 0.20),    # equal: the ramp would divide by zero
])
def test_invalid_height_thresholds_are_rejected(low, high):
    with pytest.raises(ValueError):
        FitnessParams(time_weight=0.05, height_low=low, height_high=high)


def test_height_low_zero_is_allowed():
    FitnessParams(time_weight=0.05, height_low=0.0, height_high=0.25)


def test_negative_time_weight_is_rejected():
    with pytest.raises(ValueError):
        FitnessParams(time_weight=-0.01)


def test_zero_time_weight_is_allowed():
    FitnessParams(time_weight=0.0)
