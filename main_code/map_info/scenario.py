import math
from pathlib import Path

import yaml


class ScenarioError(ValueError):
    """A scenario file could not be read or does not describe a valid map."""


def _is_pair(value, check):
    return isinstance(value, list) and len(value) == 2 and all(check(item) for item in value)


def _is_coordinate(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def load_scenario(filename):
    """Read and validate the YAML fields shared by the planner and simulator."""
    path = Path(filename)
    try:
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ScenarioError(f"{path}: could not read the map: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get("map"), dict):
        raise ScenarioError(f"{path}: expected a 'map' mapping.")

    grid = data["map"]
    dimensions = grid.get("dimensions")
    if not _is_pair(dimensions, lambda value: type(value) is int and value >= 2):
        raise ScenarioError(f"{path}: map.dimensions must contain two integers of at least 2.")

    obstacles = grid.get("obstacles", [])
    if not isinstance(obstacles, list):
        raise ScenarioError(f"{path}: map.obstacles must be a list of grid positions.")
    for index, point in enumerate(obstacles):
        if not _is_pair(point, lambda value: type(value) is int) or any(
            not 0 <= value <= limit for value, limit in zip(point, dimensions)
        ):
            raise ScenarioError(f"{path}: map.obstacles[{index}] must contain grid indices within the map.")

    polygons = grid.get("obs_vertices")
    if polygons is None and not obstacles:
        polygons = []
    if not isinstance(polygons, list):
        raise ScenarioError(f"{path}: map.obs_vertices must describe the obstacles for ORCA.")
    for index, vertices in enumerate(polygons):
        if not isinstance(vertices, list) or len(vertices) < 2 or not all(
            _is_pair(point, _is_coordinate) for point in vertices
        ):
            raise ScenarioError(f"{path}: map.obs_vertices[{index}] needs at least two finite 2D points.")
    grid["obs_vertices"] = polygons

    agents = data.get("agents", [])
    if not isinstance(agents, list):
        raise ScenarioError(f"{path}: agents must be a list.")
    for index, agent in enumerate(agents):
        if not isinstance(agent, dict):
            raise ScenarioError(f"{path}: agents[{index}] must be a mapping.")
        for field in ("start", "goal"):
            point = agent.get(field)
            if not _is_pair(point, _is_coordinate) or any(
                not 0 <= value <= limit for value, limit in zip(point, dimensions)
            ):
                raise ScenarioError(f"{path}: agents[{index}].{field} must be a finite 2D point within the map.")

    return data
