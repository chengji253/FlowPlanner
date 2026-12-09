from collections import Counter, defaultdict
import logging
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array


logger = logging.getLogger(__name__)


def solve_path_selection(robot_paths, path_costs, path_areas, occupancy, capacities, weights, time_limit):
    """Minimize the original squared congestion penalty as a linear MIP."""
    fixed_paths = []
    fixed_load = Counter()
    choice_groups = []
    path_ids = []
    areas_by_column = []
    columns_by_area = defaultdict(list)
    max_variable_load = Counter()
    area_signatures = {}

    for candidates in robot_paths:
        # Equal area predictions contribute the same congestion cost.
        best_by_areas = {}
        for path_id in candidates:
            prediction = tuple(path_areas[path_id])
            areas = area_signatures.get(prediction)
            if areas is None:
                areas = tuple((slot, area) for slot, area in enumerate(prediction)
                              if area != -1 and weights[slot] > 0)
                area_signatures[prediction] = areas
            best = best_by_areas.get(areas)
            if best is None or path_costs[path_id] < path_costs[best]:
                best_by_areas[areas] = path_id

        if not best_by_areas:
            continue
        if len(best_by_areas) == 1:
            areas, path_id = next(iter(best_by_areas.items()))
            fixed_paths.append(path_id)
            fixed_load.update(areas)
            continue

        # Count areas shared by every choice as fixed load for this robot.
        signatures = iter(best_by_areas)
        common_areas = set(next(signatures))
        for areas in signatures:
            common_areas.intersection_update(areas)
            if not common_areas:
                break
        fixed_load.update(common_areas)
        possible_areas = set()
        first_column = len(path_ids)
        for areas, path_id in best_by_areas.items():
            varying_areas = [area for area in areas if area not in common_areas]
            for area in varying_areas:
                columns_by_area[area].append(len(path_ids))
            possible_areas.update(varying_areas)
            areas_by_column.append(varying_areas)
            path_ids.append(path_id)
        choice_groups.append(range(first_column, len(path_ids)))
        max_variable_load.update(possible_areas)

    if not choice_groups:
        return fixed_paths

    objective_costs = [path_costs[path_id] for path_id in path_ids]
    variable_lower = [0.0] * len(path_ids)
    variable_upper = [1.0] * len(path_ids)
    row_start = [0]
    row_indices = []
    row_coefficients = []
    row_lower = []
    row_upper = []

    def add_row(columns, coefficients, lower_bound, upper_bound):
        row_indices.extend(columns)
        row_coefficients.extend(coefficients)
        row_start.append(len(row_indices))
        row_lower.append(lower_bound)
        row_upper.append(upper_bound)

    for group in choice_groups:
        add_row(group, [1.0] * len(group), 1.0, 1.0)

    penalty_parameters = {}
    for slot_area, columns in columns_by_area.items():
        slot, area = slot_area
        capacity = capacities[area]
        offset = occupancy.get(area, 0) + fixed_load[slot_area] - capacity
        count_limit = max_variable_load[slot_area]
        if offset + count_limit <= 0:
            continue
        weight = weights[slot] / (capacity**2 if capacity > 0 else 1)
        load_col = len(objective_costs)
        cost_col = load_col + 1
        objective_costs.extend((0.0, 1.0))
        variable_lower.extend((0.0, weight * max(0, offset)**2))
        variable_upper.extend((count_limit, weight * (offset + count_limit)**2))
        penalty_parameters[slot_area] = (offset, weight)
        add_row([*columns, load_col], [1.0] * len(columns) + [-1.0], 0.0, 0.0)

        # On integer loads, adjacent secants reproduce the weighted square exactly.
        for count in range(max(0, math.floor(-offset)), count_limit):
            left = weight * max(0, offset + count)**2
            right = weight * max(0, offset + count + 1)**2
            slope = right - left
            add_row([load_col, cost_col], [slope, -1.0], -np.inf, slope * count - left)

    matrix = csr_array(
        (row_coefficients, np.asarray(row_indices, dtype=np.int32), np.asarray(row_start, dtype=np.int32)),
        shape=(len(row_lower), len(objective_costs)),
    ).tocsc()
    integrality = np.zeros(len(objective_costs), dtype=np.uint8)
    integrality[:len(path_ids)] = 1
    result = milp(
        objective_costs,
        integrality=integrality,
        bounds=Bounds(variable_lower, variable_upper),
        constraints=LinearConstraint(matrix, row_lower, row_upper),
        options={"time_limit": time_limit},
    )
    logger.debug("HiGHS status: %s, gap %s, %s binary variables",
                 result.message, result.get("mip_gap"), len(path_ids))
    if result.x is not None:
        return fixed_paths + [path_id for path_id, value in zip(path_ids, result.x) if value > 0.5]
    if result.status != 1:
        raise RuntimeError(f"HiGHS returned no path assignment: {result.message}")

    # Construct a feasible assignment if the time limit expires before HiGHS finds one.
    logger.warning("HiGHS reached the time limit without a feasible assignment. Using greedy path selection.")
    return fixed_paths + _greedy_assignment(
        choice_groups, path_ids, objective_costs, areas_by_column, penalty_parameters,
    )


def _greedy_assignment(choice_groups, path_ids, costs, areas_by_column, penalty_parameters):
    """Select each robot's cheapest path at the load assigned so far."""
    selected = []
    counts = Counter()
    for group in choice_groups:
        best_cost = math.inf
        best_column = group.start
        for column in group:
            cost = costs[column]
            for slot_area in areas_by_column[column]:
                if slot_area in penalty_parameters:
                    offset, weight = penalty_parameters[slot_area]
                    load = offset + counts[slot_area]
                    cost += weight * (max(0, load + 1)**2 - max(0, load)**2)
            if cost < best_cost:
                best_cost = cost
                best_column = column
        selected.append(path_ids[best_column])
        counts.update(areas_by_column[best_column])
    return selected
