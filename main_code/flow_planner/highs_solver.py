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
    groups = []
    path_ids = []
    variable_areas = []
    area_columns = defaultdict(list)
    max_load = Counter()
    area_signatures = {}

    for candidates in robot_paths:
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

        signatures = iter(best_by_areas)
        common_areas = set(next(signatures))
        for areas in signatures:
            common_areas.intersection_update(areas)
            if not common_areas:
                break
        fixed_load.update(common_areas)
        possible_areas = set()
        first = len(path_ids)
        for areas, path_id in best_by_areas.items():
            varying_areas = [area for area in areas if area not in common_areas]
            for area in varying_areas:
                area_columns[area].append(len(path_ids))
            possible_areas.update(varying_areas)
            variable_areas.append(varying_areas)
            path_ids.append(path_id)
        groups.append(range(first, len(path_ids)))
        max_load.update(possible_areas)

    if not groups:
        return fixed_paths

    costs = [path_costs[path_id] for path_id in path_ids]
    lower = [0.0] * len(path_ids)
    upper = [1.0] * len(path_ids)
    row_start = [0]
    row_indices = []
    row_values = []
    row_lower = []
    row_upper = []

    def add_row(columns, coefficients, lower, upper_bound):
        row_indices.extend(columns)
        row_values.extend(coefficients)
        row_start.append(len(row_indices))
        row_lower.append(lower)
        row_upper.append(upper_bound)

    for group in groups:
        add_row(group, [1.0] * len(group), 1.0, 1.0)

    area_terms = {}
    for key, columns in area_columns.items():
        slot, area = key
        capacity = capacities[area]
        offset = occupancy.get(area, 0) + fixed_load[key] - capacity
        count_limit = max_load[key]
        if offset + count_limit <= 0:
            continue
        weight = weights[slot] / (capacity**2 if capacity > 0 else 1)
        load_col = len(costs)
        cost_col = load_col + 1
        costs.extend((0.0, 1.0))
        lower.extend((0.0, weight * max(0, offset)**2))
        upper.extend((count_limit, weight * (offset + count_limit)**2))
        area_terms[key] = (offset, weight)
        add_row([*columns, load_col], [1.0] * len(columns) + [-1.0], 0.0, 0.0)

        # On integer loads, adjacent secants reproduce the weighted square exactly.
        for count in range(max(0, math.floor(-offset)), count_limit):
            left = weight * max(0, offset + count)**2
            right = weight * max(0, offset + count + 1)**2
            slope = right - left
            add_row([load_col, cost_col], [slope, -1.0], -np.inf, slope * count - left)

    matrix = csr_array(
        (row_values, np.asarray(row_indices, dtype=np.int32), np.asarray(row_start, dtype=np.int32)),
        shape=(len(row_lower), len(costs)),
    ).tocsc()
    integrality = np.zeros(len(costs), dtype=np.uint8)
    integrality[:len(path_ids)] = 1
    result = milp(
        costs,
        integrality=integrality,
        bounds=Bounds(lower, upper),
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
    return fixed_paths + _greedy_assignment(groups, path_ids, costs, variable_areas, area_terms)


def _greedy_assignment(groups, path_ids, costs, variable_areas, area_terms):
    selected = []
    counts = Counter()
    for group in groups:
        best_cost = math.inf
        best_column = group.start
        for column in group:
            cost = costs[column]
            for area in variable_areas[column]:
                if area in area_terms:
                    offset, weight = area_terms[area]
                    load = offset + counts[area]
                    cost += weight * (max(0, load + 1)**2 - max(0, load)**2)
            if cost < best_cost:
                best_cost = cost
                best_column = column
        selected.append(path_ids[best_column])
        counts.update(variable_areas[best_column])
    return selected
