from collections import Counter
from itertools import product
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "main_code"))

from flow_planner.flow_main import Flow_planner
from flow_planner.highs_solver import solve_path_selection
from map_info.bcd import bcd, calc_connectivity
from map_info.map_info import MapInfo
from pathfinding.dijkstra import Dijkstra


class DecompositionTests(unittest.TestCase):
    def test_scan_keeps_a_free_interval_at_the_boundary(self):
        self.assertEqual(calc_connectivity(np.array([0, 1, 1])), (1, [(1, 3)]))

    def test_blank_column_separates_disconnected_cells(self):
        grid = np.array([[0, 0, 0], [1, 0, 1], [0, 0, 0]])
        cells, *_ = bcd(grid)
        self.assertGreater(cells[1, 0], 0)
        self.assertGreater(cells[1, 2], 0)
        self.assertNotEqual(cells[1, 0], cells[1, 2])


class CandidateSearchTests(unittest.TestCase):
    def test_dijkstra_accepts_edge_iterators(self):
        dijkstra = Dijkstra()
        dijkstra.init_node_edges(iter([(1, 2, 1), (2, 3, 2), (1, 3, 4)]))

        path, distance = dijkstra.shortest_path(1, 3)

        self.assertEqual((list(path), distance), ([1, 2, 3], 3))

    def test_dijkstra_rejects_negative_edges(self):
        dijkstra = Dijkstra()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            dijkstra.init_node_edges([(1, 2, -1)])

    def test_dijkstra_distinguishes_no_route_from_a_zero_length_route(self):
        dijkstra = Dijkstra()
        dijkstra.init_node_edges([(1, 2, 1), (2, 3, 2), (4, 5, 1)])

        for start, end in [(1, 5), (99, 2), (1, 99), (3, 1)]:
            with self.subTest(start=start, end=end):
                path, distance = dijkstra.shortest_path(start, end)
                self.assertFalse(path)
                self.assertEqual(distance, math.inf)

        path, distance = dijkstra.shortest_path(1, 1)
        self.assertEqual((list(path), distance), ([1], 0))
        path, distance = dijkstra.shortest_path(1, 3)
        self.assertEqual((list(path), distance), ([1, 2, 3], 3))

    def test_candidates_exclude_disconnected_routes_and_completed_robots(self):
        swarm = SimpleNamespace(
            robots_num=4,
            robot_radius=0.4,
            robot_exist=[True, True, False, True],
            current_cell=[1, 2, 1, 4],
            goal_cell=[3, 3, 3, 3],
            goal_node=[10] * 4,
            pos_all=[(0, 1)] * 4,
            goal_pos=[(0, 5)] * 4,
            des_path_node=None,
            distance=math.dist,
        )
        map_info = MapInfo(swarm, None, 1)
        map_info.node_all_adj = {
            1: {'pos': (0, 2), 'cell_down_set': {1}, 'cell_up_set': set()},
            2: {'pos': (0, 3), 'cell_down_set': set(), 'cell_up_set': {3}},
            3: {'pos': (1, 3), 'cell_down_set': set(), 'cell_up_set': {3}},
            4: {'pos': (1, 2), 'cell_down_set': {2}, 'cell_up_set': set()},
        }
        map_info.dijkstra.init_node_edges([(1, 2, 1), (2, 10, 1), (4, 3, 1)])

        self.assertEqual(
            map_info.path_set_search_purning(),
            {0: {'path_node': [1, 2, 10], 'path_length': 4, 'start_node': 1, 'end_node': 10, 'robot_idx': 0}},
        )


class PathSelectionTests(unittest.TestCase):
    def test_highs_matches_exhaustive_quadratic_objective(self):
        candidates = [[0, 1, 2], [3, 4], [], [5]]
        costs = [0.35, 0.2, 0.21, 0.1, 0.15, 0.05]
        areas = [(1, 2), (1, 2), (2, 2), (1, -1), (2, -1), (1, 2)]
        occupants = {1: 1}
        capacities = {1: 1.5, 2: 2}
        weights = [1.5, 0.3]

        def objective(choices):
            counts = Counter((slot, area) for i in choices for slot, area in enumerate(areas[i]) if area != -1)
            queue_cost = sum(
                weight * (max(0, occupants.get(area, 0) + counts[slot, area] - capacity) / capacity)**2
                for slot, weight in enumerate(weights) for area, capacity in capacities.items()
            )
            return sum(costs[i] for i in choices) + queue_cost

        selection = solve_path_selection(candidates, costs, areas, occupants, capacities, weights, 2.0)
        for group in candidates:
            if group:
                self.assertEqual(len(set(group).intersection(selection)), 1)
        expected = min(objective(choices) for choices in product(*filter(None, candidates)))
        self.assertAlmostEqual(objective(selection), expected)

    def test_timeout_without_incumbent_returns_feasible_assignment(self):
        timed_out = OptimizeResult(x=None, status=1, message="Time limit")
        with patch("flow_planner.highs_solver.milp", return_value=timed_out):
            with self.assertLogs("flow_planner.highs_solver", level="WARNING"):
                selection = solve_path_selection(
                    [[0, 1], [2]], [0.0, 0.1, 0.1], [(1,), (2,), (1,)],
                    {1: 1}, {1: 1, 2: 1}, [1], 2.0,
                )
        self.assertCountEqual(selection, [1, 2])

    def test_queue_weights_and_completed_robot_occupancy(self):
        swarm = SimpleNamespace(
            robots_num=2,
            robot_exist=[True, False],
            pos_all=[(0, 0), (0, 0)],
            resolution=1,
            L_predictive=15,
            K_horizon=3,
            queue_cost_coefficient=[1, 1, 1],
            run_cost_coefficient=0.01,
        )
        map_info = SimpleNamespace(
            map_01=np.zeros((1, 1)),
            area_map=np.array([[1]]),
            area_capacity={1: 1},
            path_all={
                0: {'path_node': [1, 10], 'path_length': 1, 'robot_idx': 0},
                1: {'path_node': [2, 10], 'path_length': 2, 'robot_idx': 0},
            },
            edge_all_adj={'1,10': {'area_info': [(1, 15)]}, '2,10': {'area_info': []}},
        )
        planner = Flow_planner(swarm, map_info)
        planner.path_all = map_info.path_all
        planner.path_area_info()
        planner.init_area_info()
        planner.compute_num_on_area()

        self.assertEqual(planner.area_num, {1: 1})
        self.assertEqual(planner.path_node_selection(), [[2, 10], []])
        planner.queue_cost_coefficient = [0, 0, 0]
        self.assertEqual(planner.path_node_selection(), [[1, 10], []])
