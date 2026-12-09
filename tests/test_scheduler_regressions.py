import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "main_code"))

from flow_planner.flow_main import Flow_planner


def make_planner(map_info=None, **swarm_fields):
    swarm = SimpleNamespace(
        L_predictive=15,
        K_horizon=3,
        queue_cost_coefficient=[1, 1, 1],
        run_cost_coefficient=0.01,
        distance=math.dist,
        **swarm_fields,
    )
    return Flow_planner(swarm, map_info)


class SchedulerRegressionTests(unittest.TestCase):
    def test_area_sampling_preserves_empty_slots_and_first_area_ties(self):
        planner = make_planner()
        self.assertEqual(planner.area_build([(10, 0.2), (20, 0.2), (-1, 0.4), (30, 0.4)]), [10, -1, 30])
        self.assertEqual(planner.area_build([(30, 0.01), (20, 0)]), [-1, -1, -1])

    def test_negative_area_length_is_reported(self):
        with self.assertRaisesRegex(ValueError, "segment lengths"):
            make_planner().area_build([(10, -0.1)])

    def test_empty_waypoint_choices_keep_the_node_position(self):
        map_info = SimpleNamespace(node_all_adj={
            0: {"node_option_pos": []},
            1: {"node_option_pos": [[0, 1], [4, 3]]},
        })
        planner = make_planner(
            map_info,
            robots_num=1,
            robot_exist=[True],
            des_path_node=[[0, 1, 2]],
            des_path_pos=[[(0, 0), (2, 2), (4, 4)]],
            pos_all=[(0, 0)],
        )
        planner.position_allocation()
        self.assertEqual(planner.swarm.des_path_pos, [[(0, 0), [0, 1], (4, 4)]])

    def test_list_positions_can_share_the_exit_load(self):
        planner = make_planner(pos_all=[(0, 0), (0, 0)])
        self.assertEqual(planner.allocation_in_node([0, 1], [[0, 0], [0.1, 0]]), {0: [0, 0], 1: [0.1, 0]})

    def test_route_ids_need_not_be_solver_column_indices(self):
        path_all = {
            7: {"path_node": [9], "path_length": 3, "robot_idx": 0},
            2: {"path_node": [8], "path_length": 1, "robot_idx": 0},
        }
        planner = make_planner(SimpleNamespace(path_all=path_all, edge_all_adj={}, area_capacity={}), robots_num=1)
        planner.path_all = path_all
        planner.path_area_info()
        planner.init_area_info()
        planner.area_num = {}
        self.assertEqual(planner.path_node_selection(), [[8]])
