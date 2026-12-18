"""Hand-made reference policies for the gait metrics (2026-12-17): standing and an open-loop trot.

They replace scripts/baseline.py, removed at the restart of 2026-11-27 (it drove position control).
Under VELOCITY_CONTROL the trot follows target angles q*(t) around the standing pose with a gentle
proportional term only, like the position control of the old baseline:

    a = clip(gain * (q* - q) / v_max, -1, 1)

Diagonal pairs FR + RL and FL + RR move half a period apart (trot), the hips stay at the standing
angle, and the calf leads or lags the thigh by `calf_phase`. The policy reads the joint angles from
the robot, not from the observation, so it works with any observation (goal task, clock). The
parameters of TROT were chosen on flat ground, 30 s, goals straight ahead (2026-12-17): with the
velocity of the target added to the action (feedforward) or with gain >= 20 most variants fell; at
gain 5 all 125 of the grid f 2.5-3.5 Hz, thigh 0.2-0.4, calf 0.15-0.35 rad stood the whole episode.
TROT is the one whose 26 grid neighbours keep the best worst-case progress (centre 0.275 m/s,
neighbours 0.16 m/s on average, worst about 0: an open-loop gait cannot hold its heading).
"""

import math

import numpy as np

# phase of each leg in periods: diagonal pairs together, half a period apart
LEG_PHASE = {"FR": 0.0, "RL": 0.0, "FL": 0.5, "RR": 0.5}

TROT = {"frequency": 3.25, "thigh_amplitude": 0.3, "calf_amplitude": 0.2, "calf_phase": math.pi / 2, "gain": 5.0}


def standing_policy():
    """Zero joint velocity: the robot holds its standing pose."""
    return lambda observation: np.zeros(12)


def trot_policy(robot, dt: float, k: int, frequency: float, thigh_amplitude: float, calf_amplitude: float,
                calf_phase: float, gain: float):
    """Open-loop trot for one episode (the time counts the policy's calls from 0)."""
    names = robot.moving_joints
    rest = np.array([robot.rest_position[name] for name in names])
    amplitude = np.array([{"hip": 0.0, "upper": thigh_amplitude, "lower": calf_amplitude}[name.split("_")[1]]
                          for name in names])
    phase = np.array([2 * math.pi * LEG_PHASE[name[:2]] + (calf_phase if "_lower_" in name else 0.0)
                      for name in names])
    omega = 2 * math.pi * frequency
    state = {"n": 0}

    def policy(observation):
        t = state["n"] * k * dt
        state["n"] += 1
        target = rest + amplitude * np.sin(omega * t + phase)
        joints = robot.get_joints_state()
        angles = np.array([joints[name][0] for name in names])
        return np.clip(gain * (target - angles) / robot.max_joint_velocity, -1.0, 1.0)

    return policy
