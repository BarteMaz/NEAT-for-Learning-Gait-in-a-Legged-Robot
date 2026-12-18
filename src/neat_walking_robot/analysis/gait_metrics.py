"""Official gait metrics of an episode (2026-12-17; definitions and sources: project doc
claude/metryki_chodu_i_literatura_1712.md, section 2).

GaitRecorder is passed to run_episode as `recorder` and samples the robot after every physics step:
joint angles, velocities and motor torques, the centre of mass of the whole robot, roll and pitch of
the trunk and the contacts of the toes. gait_metrics() turns one recording and the EpisodeMetrics of
the same episode into a GaitMetrics record. The pure functions below it take numpy arrays, so each
metric can be checked on signals with a known answer.

Metrics of the gait itself (rhythm, foot phases, roll and pitch, mean power) skip the first TRANSIENT
seconds, when the robot starts from standing; the cost of transport and the lift work per metre keep
the whole episode, like the path they are divided by.
"""

import math
from dataclasses import dataclass, fields

import numpy as np
import pybullet as p
from scipy.ndimage import uniform_filter1d

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics

G = 9.81
TRANSIENT = 2.0  # [s] skipped by the rhythm metrics
TREND_WINDOW = 1.0  # [s] moving mean removed from a joint angle before its amplitude and spectrum
# std of a detrended joint angle, in network input units ([-1, 1] over the joint range); measured 2026-12-17:
# joints of the hand-made trot 0.04, still joints of the best genomes at most 0.008
ACTIVE_AMPLITUDE = 0.02
FREQUENCY_BAND = (0.5, 10.0)  # [Hz] where the stride frequency is looked for
PHASE_TOLERANCE = 0.1  # [periods] a gait is named after a pattern when every foot phase is this close to it
MIXED_TOLERANCE = 0.2  # [periods] up to here the gait is "mixed" between the two nearest patterns
MIN_DISTANCE = 1.0  # [m] below this path the cost of transport and the lift work per metre are not defined
TOES = ("FR", "FL", "RR", "RL")

# phases of FL, RR and RL behind FR, in periods (footfall patterns of symmetrical and bounding gaits)
GAIT_PATTERNS = {
    "trot": (0.5, 0.5, 0.0),  # diagonal pairs together
    "pace": (0.5, 0.0, 0.5),  # pairs of one side together
    "bound": (0.0, 0.5, 0.5),  # front pair, then rear pair
    "pronk": (0.0, 0.0, 0.0),  # all four together
    "walk_ls": (0.5, 0.75, 0.25),  # four-beat lateral-sequence walk: RL, FL, RR, FR
    "walk_ds": (0.5, 0.25, 0.75),  # four-beat diagonal-sequence walk: RL, FR, RR, FL
}


class GaitRecorder:
    """Samples the robot after every physics step; call recording() after the episode."""

    def __init__(self, robot):
        self._robot_id = robot.robot_id
        self._client = robot.client_id
        self._joints = list(robot.moving_joints_id.values())
        self.joint_names = tuple(robot.moving_joints)
        self.joint_limits = np.array([robot.moving_joints_position_limits[name] for name in self.joint_names])
        self._links = list(range(p.getNumJoints(self._robot_id, physicsClientId=self._client)))
        self._masses = np.array([p.getDynamicsInfo(self._robot_id, i, physicsClientId=self._client)[0]
                                 for i in [-1, *self._links]])
        self.mass = float(self._masses.sum())
        self._toes = list(robot.toes_links_id.values())
        self.toe_names = tuple(robot.toes_links_id.keys())
        self._angles, self._velocities, self._torques = [], [], []
        self._com, self._roll_pitch, self._contacts = [], [], []

    def __call__(self) -> None:
        states = p.getJointStates(self._robot_id, self._joints, physicsClientId=self._client)
        self._angles.append([s[0] for s in states])
        self._velocities.append([s[1] for s in states])
        self._torques.append([s[3] for s in states])  # applied motor torque

        base_position, base_orientation = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=self._client)
        # forward kinematics: without it the links keep their positions from before the last step
        links = p.getLinkStates(self._robot_id, self._links, computeForwardKinematics=True, physicsClientId=self._client)
        # base position and linkWorldPosition are the centers of mass of the links
        positions = np.array([base_position, *[state[0] for state in links]])
        self._com.append(self._masses @ positions / self.mass)
        self._roll_pitch.append(p.getEulerFromQuaternion(base_orientation)[0:2])
        self._contacts.append([int(len(p.getContactPoints(bodyA=self._robot_id, linkIndexA=toe,
                                                         physicsClientId=self._client)) > 0)
                               for toe in self._toes])

    def recording(self, dt: float, k: int) -> "GaitRecording":
        return GaitRecording(
            dt=dt, k=k, mass=self.mass, joint_names=self.joint_names, joint_limits=self.joint_limits,
            toe_names=self.toe_names, angles=np.array(self._angles), velocities=np.array(self._velocities),
            torques=np.array(self._torques), com=np.array(self._com), roll_pitch=np.array(self._roll_pitch),
            contacts=np.array(self._contacts),
        )


@dataclass(frozen=True)
class GaitRecording:
    dt: float  # physics step [s]; one row per physics step
    k: int  # physics steps per action
    mass: float  # [kg]
    joint_names: tuple[str, ...]
    joint_limits: np.ndarray  # (12, 2) [rad]
    toe_names: tuple[str, ...]
    angles: np.ndarray  # (n, 12) [rad]
    velocities: np.ndarray  # (n, 12) [rad/s]
    torques: np.ndarray  # (n, 12) [N m]
    com: np.ndarray  # (n, 3) centre of mass of the whole robot [m]
    roll_pitch: np.ndarray  # (n, 2) [rad]
    contacts: np.ndarray  # (n, 4) 0/1 per toe


@dataclass(frozen=True)
class GaitMetrics:
    # A. task (from EpisodeMetrics)
    goals_reached: int
    progress_speed: float  # mean progress towards the goals [m/s]
    early_end: bool  # fall, body contact or wall before the time limit
    duration: float  # [s]
    # B. posture and stability
    mean_height: float  # trunk above the ground [m]
    body_contact_share: float
    roll_std: float  # [rad], steady state
    pitch_std: float  # [rad], steady state
    # C. energy
    path_length: float  # horizontal path of the centre of mass, sampled once per action [m]
    mean_power: float  # mean mechanical power of the motors in the steady state, sum of |torque * velocity| [W]
    cost_of_transport: float  # energy / (m g path) [-]
    com_height_std: float  # std of the height of the centre of mass [m]
    lift_work_per_distance: float  # sum of the rises of the centre of mass (once per action) / path = W+ / (m g path) [-]
    # D. gait pattern
    stride_frequency: float  # [Hz]
    stride_length: float  # path / duration / stride frequency [m]
    regularity: float  # autocorrelation of the active joints at one stride period, 1 = perfectly periodic
    active_joints: int
    duty_factor_fr: float
    duty_factor_fl: float
    duty_factor_rr: float
    duty_factor_rl: float
    phase_fl: float  # behind FR, in periods [0, 1)
    phase_rr: float
    phase_rl: float
    gait: str  # a GAIT_PATTERNS name, "mixed:<nearest>/<second>", irregular, not_all_legs or no_rhythm
    lateral_phase: float  # delay of the hind foot after the fore foot of the same side [periods]
    diagonal_dissociation: float  # how far the feet of each diagonal pair are apart [periods], 0 in a pure trot
    symmetry_duty: float  # left-right symmetry index of the duty factor (0 = symmetric)
    symmetry_touchdowns: float


GAIT_FIELDS = [f.name for f in fields(GaitMetrics)]


# --- pure functions -----------------------------------------------------------------------------------

def to_input_units(angles: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Joint angles scaled to [-1, 1] over each joint's range, as the network sees them."""
    return 2 * (angles - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0


def detrend(signal: np.ndarray, window: int) -> np.ndarray:
    """Signal minus its moving mean over `window` samples (removes slow drift of the posture)."""
    return signal - uniform_filter1d(signal, size=max(window, 1), axis=0, mode="nearest")


def dominant_frequency(signal: np.ndarray, fs: float, band: tuple[float, float] = FREQUENCY_BAND) -> float:
    """Frequency of the largest peak of the amplitude spectrum within `band` [Hz]."""
    spectrum = np.abs(np.fft.rfft(signal - signal.mean()))
    frequencies = np.fft.rfftfreq(len(signal), 1 / fs)
    inside = (frequencies >= band[0]) & (frequencies <= band[1])
    if not inside.any():
        return math.nan
    return float(frequencies[inside][np.argmax(spectrum[inside])])


def autocorrelation(signal: np.ndarray, lag: int) -> float:
    """Normalised correlation of a zero-mean signal with itself `lag` samples later."""
    if not 0 < lag < len(signal):
        return math.nan
    a, b = signal[:-lag], signal[lag:]
    norm = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / norm if norm > 0 else math.nan


def rhythm(angles: np.ndarray, limits: np.ndarray, fs: float) -> tuple[np.ndarray, float, float]:
    """Active joints (mask), stride frequency (lower median of their dominant frequencies) and regularity
    (mean autocorrelation of the active joints at one stride period)."""
    detrended = detrend(to_input_units(angles, limits), round(TREND_WINDOW * fs))
    active = detrended.std(axis=0) >= ACTIVE_AMPLITUDE
    if not active.any():
        return active, math.nan, math.nan
    # the lower median: always a peak of one of the joints (an even count would otherwise give the mean of
    # two peaks, e.g. 2.25 Hz from 1.5 and 3 Hz) and, with harmonics, the base rhythm rather than its multiple
    frequency = float(np.percentile([dominant_frequency(detrended[:, j], fs) for j in np.flatnonzero(active)], 50,
                                    method="lower"))
    if math.isnan(frequency):
        return active, math.nan, math.nan
    lag = round(fs / frequency)
    regularity = float(np.nanmean([autocorrelation(detrended[:, j], lag) for j in np.flatnonzero(active)]))
    return active, frequency, regularity


def foot_phases(contacts: np.ndarray, period: int) -> np.ndarray:
    """Phase of every foot behind the first one, in periods [0, 1): the lag in [0, period) with the
    largest correlation between the first foot's contact and the foot's contact that much later.
    NaN for a foot whose contact never changes (and for all when the first foot's never changes)."""
    centred = contacts - contacts.mean(axis=0)
    moving = centred.std(axis=0) > 0
    phases = np.full(contacts.shape[1] - 1, math.nan)
    if not moving[0] or period < 2 or len(contacts) <= period:
        return phases
    reference = centred[:-period, 0]
    for i in range(1, contacts.shape[1]):
        if not moving[i]:
            continue
        scores = [float(reference @ centred[lag:lag + len(reference), i]) for lag in range(period)]
        phases[i - 1] = int(np.argmax(scores)) / period
    return phases


def _circular_distance(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def classify_gait(phases: np.ndarray) -> str:
    """Gait from the phases of FL, RR and RL behind FR: the nearest pattern (largest phase distance)
    within PHASE_TOLERANCE, "mixed:<nearest>/<second>" up to MIXED_TOLERANCE, otherwise irregular."""
    if np.isnan(phases).any():
        return "not_all_legs"
    distances = sorted((max(_circular_distance(a, b) for a, b in zip(phases, pattern)), name)
                       for name, pattern in GAIT_PATTERNS.items())
    (nearest_distance, nearest), (_, second) = distances[0], distances[1]
    if nearest_distance <= PHASE_TOLERANCE:
        return nearest
    if nearest_distance <= MIXED_TOLERANCE:
        return f"mixed:{nearest}/{second}"
    return "irregular"


def lateral_phase(phases: np.ndarray) -> float:
    """Mean delay of the hind foot after the fore foot of the same side (RR after FR, RL after FL)."""
    fl, rr, rl = phases
    return float(np.mean([rr % 1.0, (rl - fl) % 1.0]))


def diagonal_dissociation(phases: np.ndarray) -> float:
    """Mean phase distance within the diagonal pairs (RL from FR, RR from FL)."""
    fl, rr, rl = phases
    return float(np.mean([_circular_distance(rl, 0.0), _circular_distance(rr, fl)]))


def cost_of_transport(torques: np.ndarray, velocities: np.ndarray, dt: float, mass: float, distance: float) -> float:
    """Mechanical cost of transport: sum over steps and joints of |torque * velocity| * dt / (m g d)."""
    if distance < MIN_DISTANCE:
        return math.nan
    return float(np.abs(torques * velocities).sum() * dt / (mass * G * distance))


def lift_work_per_distance(com_height: np.ndarray, distance: float) -> float:
    """Sum of the rises of the centre of mass divided by the path: W+ / (m g d), dimensionless."""
    if distance < MIN_DISTANCE:
        return math.nan
    return float(np.clip(np.diff(com_height), 0.0, None).sum() / distance)


def horizontal_path(com: np.ndarray, every: int) -> float:
    """Length of the horizontal path of the centre of mass, sampled every `every` rows."""
    xy = com[::every, :2]
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def symmetry_index(left: float, right: float) -> float:
    """|L - R| / (0.5 (L + R)); 0 = symmetric, NaN when both are 0."""
    mean = 0.5 * (left + right)
    return abs(left - right) / mean if mean > 0 else math.nan


# --- one episode ---------------------------------------------------------------------------------------

def _mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else math.nan


def _std(values: np.ndarray) -> float:
    return float(values.std()) if len(values) else math.nan


def gait_metrics(recording: GaitRecording, metrics: EpisodeMetrics) -> GaitMetrics:
    fs = 1.0 / recording.dt
    duration = metrics.duration
    path = horizontal_path(recording.com, recording.k)

    # steady state: every metric of the gait itself skips the start from standing (cost of transport and
    # lift work keep the whole episode, like the path they are divided by)
    steady = slice(round(TRANSIENT * fs), None)
    order = [recording.toe_names.index(f"{toe}_toe") for toe in TOES]  # phases are measured behind FR
    angles, contacts = recording.angles[steady], recording.contacts[steady][:, order]
    frequency = regularity = math.nan
    phases = np.full(3, math.nan)
    active_joints, period = 0, 0
    if len(angles) > round(2 * fs):  # at least 2 s after the transient
        active, frequency, regularity = rhythm(angles, recording.joint_limits, fs)
        active_joints = int(active.sum())
        # period of the footfalls from the contacts of FR; from the joints only when FR never lifts
        # (joints may move at a multiple of the stepping rhythm)
        stepping = dominant_frequency(contacts[:, 0].astype(float), fs) if contacts[:, 0].std() > 0 else math.nan
        base = stepping if not math.isnan(stepping) else frequency
        period = round(fs / base) if not math.isnan(base) else 0
        if period:
            phases = foot_phases(contacts, period)
    gait = classify_gait(phases) if period else "no_rhythm"

    duty = {name[:2]: metrics.duty_factor[name] for name in metrics.duty_factor}
    rate = {name[:2]: metrics.touchdowns[name] / duration for name in metrics.touchdowns}
    speed = path / duration if duration > 0 else math.nan

    return GaitMetrics(
        goals_reached=metrics.goals_reached,
        progress_speed=_mean(metrics.goal_progress_list),
        early_end=metrics.end_reason != EndReason.TIME_LIMIT,
        duration=duration,
        mean_height=_mean(metrics.body_height_list),
        body_contact_share=_mean(metrics.body_contact_detection_list),
        roll_std=_std(recording.roll_pitch[steady, 0]),
        pitch_std=_std(recording.roll_pitch[steady, 1]),
        path_length=path,
        mean_power=_mean(np.abs(recording.torques[steady] * recording.velocities[steady]).sum(axis=1)),
        cost_of_transport=cost_of_transport(recording.torques, recording.velocities, recording.dt, recording.mass, path),
        com_height_std=float(recording.com[:, 2].std()),
        # once per action, like the path (sampling every physics step adds about 5% of contact jitter)
        lift_work_per_distance=lift_work_per_distance(recording.com[::recording.k, 2], path),
        stride_frequency=frequency,
        stride_length=speed / frequency if frequency > 0 else math.nan,  # NaN > 0 is False
        regularity=regularity,
        active_joints=active_joints,
        duty_factor_fr=duty["FR"], duty_factor_fl=duty["FL"], duty_factor_rr=duty["RR"], duty_factor_rl=duty["RL"],
        phase_fl=float(phases[0]), phase_rr=float(phases[1]), phase_rl=float(phases[2]),
        gait=gait,
        lateral_phase=lateral_phase(phases),
        diagonal_dissociation=diagonal_dissociation(phases),
        symmetry_duty=symmetry_index(0.5 * (duty["FL"] + duty["RL"]), 0.5 * (duty["FR"] + duty["RR"])),
        symmetry_touchdowns=symmetry_index(0.5 * (rate["FL"] + rate["RL"]), 0.5 * (rate["FR"] + rate["RR"])),
    )
