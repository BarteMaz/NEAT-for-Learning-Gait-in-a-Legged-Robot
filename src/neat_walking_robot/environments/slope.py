from dataclasses import dataclass

import numpy as np
import pybullet as p

from neat_walking_robot.environments.base import BaseEnvironment, BaseEnvironmentData


@dataclass(frozen=True, kw_only=True)
class SlopeEnvironmentData(BaseEnvironmentData):
    slope_range: float
    incline: float

    def __post_init__(self):
        super().__post_init__()
        if self.track_length != self.track_width:
            raise ValueError("For Slope Environment track length must be equal to track_width")
        if self.incline < 0 or self.incline > 30:
            raise ValueError(f"Incline ({self.incline}) must be between 0 and 30 degree")
        max_ground_height = np.tan(np.deg2rad(self.incline)) * self.slope_range
        if self.wall_height <= max_ground_height:
            raise ValueError(
                f"For SlopeEnvironment wall height ({self.wall_height}) must be larger then max ground height ({max_ground_height}) indicated by incline ({self.incline}) ")
        x_start, y_start = self.start_pos
        if abs(x_start) > self.buffer_space or abs(y_start) > self.buffer_space:
            raise ValueError("For SlopeEnvironment start position must be within starting platform")
        if self.slope_range <= 0:
            raise ValueError("For SlopeEnvironment range of the slope must be greater than 0")
        if self.slope_range + self.buffer_space >= self.track_length / 2:
            raise ValueError("For SlopeEnvironment range of the slope + buffer_space must be less than half of track_length")

class SlopeEnvironment(BaseEnvironment[SlopeEnvironmentData]):
    def __init__(self, params: SlopeEnvironmentData, client: int, seed: int):
        super().__init__(params, client, seed)
        self.alpha = np.deg2rad(self.params.incline)
        # initial lengths
        self.platform_range = params.buffer_space
        self.slope_range = params.slope_range
        self.platform_a = params.track_length / 2 - (self.platform_range + self.slope_range)
        self.platform_b = (self.slope_range + self.platform_range) * 2

        # slope
        self.slope_length = self.slope_range / np.cos(self.alpha)
        half_extended_length = (self.slope_length + self.params.ground_thickness * np.tan(self.alpha)) / 2
        self.slope_z_shift = half_extended_length * np.sin(self.alpha) - self.params.ground_thickness / 2 / np.cos(self.alpha)
        self.slope_xy_shift = self.platform_range + half_extended_length * np.cos(self.alpha)

        # platforms
        self.platform_xy_shift = (params.track_length - self.platform_a) / 2
        self.platform_z_shift = self.slope_range * np.tan(self.alpha) - self.params.ground_thickness / 2

        self.ground = self.build_ground()

    def build_ground(self):
        ground_collision = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[
                [self.platform_range,           self.platform_range,    self.params.ground_thickness / 2],  # start platform
                [self.platform_b / 2,           self.slope_length / 2,  self.params.ground_thickness / 2],  # slope ^
                [self.slope_length / 2,         self.platform_b / 2,    self.params.ground_thickness / 2],  # slope >
                [self.platform_b / 2,           self.slope_length / 2,  self.params.ground_thickness / 2],  # slope v
                [self.slope_length / 2,         self.platform_b / 2,    self.params.ground_thickness / 2],  # slope <
                [self.params.track_length / 2,  self.platform_a / 2,    self.params.ground_thickness / 2],  # platform ^
                [self.platform_a / 2,           self.platform_b / 2,    self.params.ground_thickness / 2],  # platform >
                [self.params.track_length / 2,  self.platform_a / 2,    self.params.ground_thickness / 2],  # platform v
                [self.platform_a / 2,           self.platform_b / 2,    self.params.ground_thickness / 2]   # platform <
            ],
            collisionFramePositions=[
                [0,                         0,                          -self.params.ground_thickness / 2], # start platform
                [0,                         -self.slope_xy_shift,       self.slope_z_shift],                # slope ^
                [self.slope_xy_shift,       0,                          self.slope_z_shift],                # slope >
                [0,                         self.slope_xy_shift,        self.slope_z_shift],                # slope v
                [-self.slope_xy_shift,      0,                          self.slope_z_shift],                # slope <
                [0,                         -self.platform_xy_shift,    self.platform_z_shift],             # platform ^
                [self.platform_xy_shift,    0,                          self.platform_z_shift],             # platform >
                [0,                         self.platform_xy_shift,     self.platform_z_shift],             # platform v
                [-self.platform_xy_shift,   0,                          self.platform_z_shift]              # platform <
            ],
            collisionFrameOrientations=[
                [0.0, 0.0, 0.0, 1.0],
                p.getQuaternionFromEuler([-self.alpha, 0, 0]),
                p.getQuaternionFromEuler([0, -self.alpha, 0]),
                p.getQuaternionFromEuler([self.alpha, 0, 0]),
                p.getQuaternionFromEuler([0, self.alpha, 0]),
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0]
            ],
            physicsClientId=self.client
        )
        ground = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=ground_collision,
            basePosition=[0,0,0],
            physicsClientId=self.client
        )
        p.changeVisualShape(ground, -1, rgbaColor=[0.6, 0.7, 0.6, 1], physicsClientId=self.client)
        p.changeDynamics(ground, -1, lateralFriction=self.params.friction, physicsClientId=self.client)

        return ground

    def get_ground_level(self, x: float, y: float):
        return np.tan(self.alpha) * np.clip(max(abs(x), abs(y)) - self.platform_range, 0, self.slope_range)

