from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

from main_code.ORCA.Vector2 import Vector2
from main_code.Simu_ORCA_flow import Simu_ORCA_flow
from main_code.map_info.scenario import ScenarioError


MAP = Path(__file__).resolve().parents[1] / "main_code" / "map_yaml" / "map-500-3.yaml"


class SimulationStateTests(unittest.TestCase):
    def test_out_of_bounds_robot_does_not_block_other_position_updates(self):
        simulation = Simu_ORCA_flow.__new__(Simu_ORCA_flow)
        simulation.resolution = 1
        simulation.mapInfo = SimpleNamespace(map_all=np.array([[1, 1], [1, 2]]))
        simulation.swarm = SimpleNamespace(pos_all=[None, None], current_cell=[3, 3])
        simulation.simulator = SimpleNamespace(
            agents_=[
                SimpleNamespace(position_=Vector2(-0.5, 1), agent_exist_=True),
                SimpleNamespace(position_=Vector2(1, 1), agent_exist_=True),
            ]
        )

        simulation.update_state()

        self.assertEqual(simulation.swarm.pos_all, [[-0.5, 1], [1, 1]])
        self.assertEqual(simulation.swarm.current_cell, [3, 2])

    def test_switching_waypoints_uses_new_target_in_same_step(self):
        simulation = Simu_ORCA_flow.__new__(Simu_ORCA_flow)
        simulation.reach_dis_inter = 2
        path = [[1, 0], [0, 4]]
        simulation.swarm = SimpleNamespace(des_path_pos=[path], update_state_idx=lambda _: path.pop(0))
        simulation.simulator = SimpleNamespace(
            agents_=[SimpleNamespace(position_=Vector2(), agent_exist_=True)],
            setAgentPrefVelocity=Mock(),
        )

        simulation.set_preferred_velocities()

        simulation.simulator.setAgentPrefVelocity.assert_called_once_with(0, Vector2(0, 1))

    def test_resuming_preserves_rescheduling_phase_and_clock(self):
        simulation = Simu_ORCA_flow(MAP, save_plots=False, robot_limit=1)
        simulation.init_simulation_area_planner()

        original_schedule = simulation.flow_area_planner_run
        simulation.flow_area_planner_run = Mock(wraps=original_schedule)
        with redirect_stdout(StringIO()):
            simulation.main(max_steps=19)
            simulation.flow_area_planner_run.assert_not_called()
            simulation.main(max_steps=1)

        simulation.flow_area_planner_run.assert_called_once_with()
        self.assertEqual(simulation.steps_completed, 20)
        self.assertAlmostEqual(simulation.simulator.getGlobalTime(), 2.0)

    def test_reinitialization_restores_start_state_without_duplicating_agents(self):
        simulation = Simu_ORCA_flow(MAP, save_plots=False, robot_limit=1)
        simulation.init_simulation_area_planner()
        position = simulation.simulator.getAgentPosition(0)
        start = Vector2(position.x_, position.y_)
        obstacle_count = len(simulation.simulator.obstacles_)
        with redirect_stdout(StringIO()):
            simulation.main(max_steps=10)
        self.assertNotEqual(simulation.simulator.getAgentPosition(0), start)

        simulation.init_simulation_area_planner()

        self.assertEqual(simulation.simulator.getNumAgents(), 1)
        self.assertEqual(len(simulation.simulator.obstacles_), obstacle_count)
        self.assertEqual(simulation.simulator.getAgentPosition(0), start)
        self.assertEqual(simulation.simulator.getGlobalTime(), 0)
        self.assertEqual(simulation.steps_completed, 0)


class ScenarioInputTests(unittest.TestCase):
    def test_invalid_coordinates_identify_the_yaml_field(self):
        for obstacles, goal, field in (
            ([[-1, 2]], [6, 7], r"map\.obstacles\[0\]"),
            ([], [float("nan"), 7], r"agents\[0\]\.goal"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.yaml"
                path.write_text(yaml.safe_dump({
                    "map": {"dimensions": [10, 10], "obstacles": obstacles, "obs_vertices": []},
                    "agents": [{"start": [5, 2], "goal": goal}],
                }), encoding="utf-8")
                with self.assertRaisesRegex(ScenarioError, field):
                    Simu_ORCA_flow(path, save_plots=False)
