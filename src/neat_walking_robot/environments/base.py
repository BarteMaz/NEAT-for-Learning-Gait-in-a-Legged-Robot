from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

import pybullet as p


@dataclass(frozen=True, kw_only=True)
class BaseEnvironmentData:
    track_length: float
    track_width: float
    wall_height: float
    wall_thickness: float
    ground_thickness: float
    friction: float
    start_pos: tuple[float, float] = (0, 0)
    lowest_ground_point: float = 0.0
    buffer_space: float = 0.5

    def __post_init__(self):
        # Check for negatives
        if self.track_length <= self.buffer_space:
            raise ValueError(f"Track length must be greater than {self.buffer_space}")
        if self.track_width <= self.buffer_space:
            raise ValueError(f"Track width must be greater than {self.buffer_space}")
        if self.wall_height <= 0:
            raise ValueError("Wall height must be greater than 0")
        if self.wall_thickness <= 0:
            raise ValueError("Wall thickness must be greater than 0")
        if self.friction <= 0:
            raise ValueError("Friction must be greater than 0")
        if self.ground_thickness <= 0:
            raise ValueError("Ground height must be greater than 0")
        # Check for contradictions
        x_start, y_start = self.start_pos
        if x_start < -(self.track_length / 2 - self.buffer_space) or x_start > (self.track_length / 2 - self.buffer_space):
            x_range = f"(-{self.track_length / 2 - self.buffer_space}, {self.track_length / 2 - self.buffer_space})"
            raise ValueError(f"Coordinate x ({x_start}) of start_pos must be within range: {x_range}")
        if y_start < -(self.track_width / 2 - self.buffer_space) or y_start > (self.track_width / 2 - self.buffer_space):
            y_range = f"(-{self.track_width / 2 - self.buffer_space}, {self.track_width / 2 - self.buffer_space})"
            raise ValueError(f"Coordinate y ({y_start}) of start_pos must be within range: {y_range}")

ParamsT = TypeVar("ParamsT", bound=BaseEnvironmentData)


class BaseEnvironment(ABC, Generic[ParamsT]):
    def __init__(self, params: ParamsT, client: int, seed: int):
        self.seed = seed
        self.params = params
        self.client = client
        self.wall_left, self.wall_right = self.build_side_walls()
        self.wall_front, self.wall_back = self.build_front_and_back_wall()
        self.ground = None

    def build_static_box(self, dimensions, position, color):
        collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=dimensions,
            physicsClientId=self.client
        )
        visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=dimensions,
            rgbaColor=color,
            physicsClientId=self.client
        )
        object_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=position,
            physicsClientId=self.client
        )
        return object_id

    def build_side_walls(self):
        wall_left = self.build_static_box(
            [self.params.track_length / 2, self.params.wall_thickness / 2,
             (self.params.wall_height - self.params.lowest_ground_point) / 2],
            [0, -(self.params.track_width + self.params.wall_thickness) / 2,
             (self.params.wall_height + self.params.lowest_ground_point) / 2],
            [0, 0, 1, 1]
        )
        wall_right = self.build_static_box(
            [self.params.track_length / 2, self.params.wall_thickness / 2,
             (self.params.wall_height - self.params.lowest_ground_point) / 2],
            [0, (self.params.track_width + self.params.wall_thickness) / 2,
             (self.params.wall_height + self.params.lowest_ground_point) / 2],
            [0, 0, 1, 1]
        )
        return wall_left, wall_right

    def build_front_and_back_wall(self):
        wall_front = self.build_static_box(
            [self.params.wall_thickness / 2, self.params.track_width / 2,
             (self.params.wall_height - self.params.lowest_ground_point) / 2],
            [(self.params.track_length + self.params.wall_thickness) / 2, 0,
             (self.params.wall_height + self.params.lowest_ground_point) / 2],
            [0, 0, 1, 1]
        )
        wall_back = self.build_static_box(
            [self.params.wall_thickness / 2, self.params.track_width / 2,
             (self.params.wall_height - self.params.lowest_ground_point) / 2],
            [-(self.params.track_length + self.params.wall_thickness) / 2, 0,
             (self.params.wall_height + self.params.lowest_ground_point) / 2],
            [0, 0, 1, 1]
        )

        return wall_front, wall_back

    def get_starting_pos(self):
        return [self.params.start_pos[0], self.params.start_pos[1], self.get_ground_level(self.params.start_pos[0], self.params.start_pos[1])]

    @abstractmethod
    def build_ground(self) -> int: ...

    @abstractmethod
    def get_ground_level(self, x: float, y: float) -> float: ...
