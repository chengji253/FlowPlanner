"""Boustrophedon cellular decomposition for binary occupancy grids."""

from itertools import groupby
from typing import List, Tuple

import numpy as np


Slice = List[Tuple[int, int]]


def calc_connectivity(slice: np.ndarray) -> Tuple[int, Slice]:
    """Return the number and half-open intervals of free runs in one column."""
    runs = []
    previous_value = 0
    run_start = None
    for index, value in enumerate(slice):
        if previous_value == 0 and value == 1:
            run_start = index
        elif previous_value == 1 and value == 0 and run_start is not None:
            runs.append((run_start, index))
            run_start = None
        previous_value = value

    if run_start is not None:
        runs.append((run_start, len(slice)))
    return len(runs), runs


def get_adjacency_matrix(parts_left: Slice, parts_right: Slice) -> np.ndarray:
    """Mark the free runs that overlap across two adjacent columns."""
    overlaps = np.zeros((len(parts_left), len(parts_right)))
    for left_index, (left_start, left_end) in enumerate(parts_left):
        for right_index, (right_start, right_end) in enumerate(parts_right):
            if min(left_end, right_end) - max(left_start, right_start) > 0:
                overlaps[left_index, right_index] = 1
    return overlaps


def remove_duplicates(in_list):
    """Sort the input list in place and return one value per equal group."""
    in_list.sort()
    return [value for value, _ in groupby(in_list)]


def _label_connected_runs(overlaps, previous_cell_ids, next_cell_id):
    """Carry over cells that persist and label splits, merges, and new runs."""
    cell_ids = [0] * overlaps.shape[1]
    for previous_index, row in enumerate(overlaps):
        connected = np.flatnonzero(row)
        if len(connected) == 1:
            cell_ids[connected[0]] = previous_cell_ids[previous_index]
        elif len(connected) > 1:
            for index in connected:
                cell_ids[index] = next_cell_id
                next_cell_id += 1

    # A merge supersedes any label inherited or assigned during the split pass.
    for index, column in enumerate(overlaps.T):
        if np.count_nonzero(column) != 1:
            cell_ids[index] = next_cell_id
            next_cell_id += 1
    return cell_ids, next_cell_id


def bcd(
    erode_img: np.ndarray,
) -> Tuple[np.ndarray, int, List[int], dict, List[List[int]]]:
    """Sweep the columns of a binary grid to label connected free-space cells.

    Returns the labeled grid, next unused cell ID, cell IDs in discovery order,
    recorded column intervals by cell, and groups of cells separated in a
    column. Occupied pixels remain zero.
    """
    assert erode_img.ndim == 2, "Map should be single channel."
    previous_runs = []
    previous_cell_ids = []
    next_cell_id = 1
    labeled_map = np.copy(erode_img)
    cell_boundaries = {}
    separated_cells = []

    for column in range(erode_img.shape[1]):
        run_count, runs = calc_connectivity(erode_img[:, column])
        if not runs:
            cell_ids = []
        elif not previous_runs:
            cell_ids = list(range(next_cell_id, next_cell_id + run_count))
            next_cell_id += run_count
        else:
            overlaps = get_adjacency_matrix(previous_runs, runs)
            cell_ids, next_cell_id = _label_connected_runs(overlaps, previous_cell_ids, next_cell_id)

        for cell_id, (start, end) in zip(cell_ids, runs):
            labeled_map[start:end, column] = cell_id

        # Preserve the existing boundary representation for single-run columns.
        if len(cell_ids) == 1:
            cell_boundaries.setdefault(cell_ids[0], []).append(runs)
        elif len(cell_ids) > 1:
            separated_cells.append(cell_ids)
            for cell_id, run in zip(cell_ids, runs):
                cell_boundaries.setdefault(cell_id, []).append(run)

        previous_runs = runs
        previous_cell_ids = cell_ids

    return labeled_map, next_cell_id, list(cell_boundaries), cell_boundaries, remove_duplicates(separated_cells)
