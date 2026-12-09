from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from main_code.Simu_ORCA_flow import Simu_ORCA_flow
from main_code.map_info.bcd import bcd
from main_code.map_info.map_info import MapInfo
from main_code.map_info.scenario import ScenarioError


class MapGeometryTests(unittest.TestCase):
    def test_open_map_retains_its_only_cell_and_reaches_the_goal(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "open.yaml"
            filename.write_text(
                "map:\n  dimensions: [20, 20]\n"
                "agents:\n  - start: [3, 3]\n    goal: [16, 16]\n",
                encoding="utf-8",
            )
            simulation = Simu_ORCA_flow(filename, save_plots=False)
            simulation.init_simulation_area_planner()

        self.assertEqual(simulation.mapInfo.number_cells, 1)
        self.assertEqual(simulation.swarm.des_path_node, [[simulation.mapInfo.end_node]])
        with redirect_stdout(StringIO()) as output:
            simulation.main()
        self.assertIn("Reached goal: 1/1", output.getvalue())

    def test_fully_blocked_grid_reports_missing_free_cells(self):
        map_info = MapInfo(SimpleNamespace(robot_radius=0.4), "blocked.yaml", 1)
        map_info._process_bcd_output(np.zeros((3, 3), dtype=int), 1)
        with self.assertRaisesRegex(ScenarioError, "no free cells"):
            map_info.extract_info()

    def test_zero_length_edge_samples_fractional_coordinates(self):
        map_info = MapInfo(SimpleNamespace(robot_radius=0.4), None, 1)
        areas = np.arange(16).reshape(4, 4)
        self.assertEqual(
            map_info.find_path_area_len([3.75, 1.5], (3.75, 1.5), areas),
            [(14, 0.0)],
        )

    def test_rebuilding_map_replaces_the_previous_graph(self):
        scenario = {
            "map": {
                "dimensions": [20, 20],
                "obstacles": [[x, y] for x in range(8, 12) for y in range(9, 11)],
                "obs_vertices": [],
            },
            "agents": [],
        }
        swarm = SimpleNamespace(robot_radius=0.4, robots_num=1)
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "rebuild.yaml"
            filename.write_text(yaml.safe_dump(scenario), encoding="utf-8")
            map_info = MapInfo(swarm, filename, 1)
            map_info.init_main_yaml(plot_directory=None)
            self.assertTrue(map_info.edge_all_adj)
            map_info._get_dijkstra_path(map_info.start_node, map_info.end_node)
            self.assertTrue(map_info.dijkstra_result)

            scenario["map"]["obstacles"] = []
            filename.write_text(yaml.safe_dump(scenario), encoding="utf-8")
            map_info.init_main_yaml(plot_directory=None)

        self.assertEqual(map_info.number_cells, 1)
        self.assertFalse(map_info.edge_all_adj)
        self.assertFalse(map_info.dijkstra_result)

    def test_bcd_tracks_the_remaining_cell_when_parallel_cell_ends(self):
        grid = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 0]])
        _, _, _, cell_boundaries, _ = bcd(grid)
        self.assertEqual(len(cell_boundaries[1]), 3)
        self.assertEqual(len(cell_boundaries[2]), 1)
