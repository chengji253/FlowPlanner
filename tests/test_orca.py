import unittest

from main_code.ORCA.ORCA_Simulator import ORCA_Simulator
from main_code.ORCA.Vector2 import Vector2


def make_simulator(max_neighbors=3):
    return ORCA_Simulator(
        timeStep=0.1,
        neighborDist=20.0,
        maxNeighbors=max_neighbors,
        timeHorizon=5.0,
        timeHorizonObst=5.0,
        radius=0.5,
        maxSpeed=1.0,
    )


class OrcaSimulatorTests(unittest.TestCase):
    def test_empty_step_advances_time(self):
        simulator = make_simulator()
        simulator.doStep()
        self.assertAlmostEqual(simulator.getGlobalTime(), 0.1)

    def test_default_horizons_are_unused_without_neighbors(self):
        simulator = ORCA_Simulator(timeStep=0.1, maxSpeed=1.0)
        agent = simulator.addAgent(Vector2())
        simulator.setAgentPrefVelocity(agent, Vector2(1.0, 0.0))

        simulator.doStep()

        self.assertEqual(simulator.getAgentPosition(agent), Vector2(0.1, 0.0))

    def test_step_excludes_finished_agents(self):
        simulator = make_simulator()
        finished = simulator.addAgent(Vector2(0.0, 0.0))
        active = simulator.addAgent(Vector2(5.0, 0.0))
        simulator.setAgentPrefVelocity(finished, Vector2(1.0, 0.0))
        simulator.agents_[finished].agent_exist_ = False

        simulator.doStep()

        self.assertEqual(simulator.getAgentPosition(finished), Vector2(0.0, 0.0))
        self.assertEqual(simulator.getAgentNumAgentNeighbors(active), 0)

        simulator.agents_[active].agent_exist_ = False
        simulator.doStep()
        self.assertAlmostEqual(simulator.getGlobalTime(), 0.2)

    def test_neighbor_limit_keeps_the_closest_agent(self):
        for positions in (
            [0, 1, 3],
            [0, 1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 16, -10],
        ):
            with self.subTest(positions=positions):
                simulator = make_simulator(max_neighbors=1)
                for position in positions:
                    simulator.addAgent(Vector2(position, 0.0))

                simulator.doStep()

                self.assertEqual(simulator.getAgentNumAgentNeighbors(0), 1)
                self.assertEqual(simulator.getAgentAgentNeighbor(0, 0), 1)

    def test_coincident_agents_can_separate(self):
        simulator = make_simulator()
        left = simulator.addAgent(Vector2(0.0, 0.0))
        right = simulator.addAgent(Vector2(0.0, 0.0))

        simulator.doStep()

        left_velocity = simulator.getAgentVelocity(left)
        right_velocity = simulator.getAgentVelocity(right)
        self.assertEqual(left_velocity, -right_velocity)
        self.assertGreater(left_velocity * left_velocity, 0.0)
        self.assertNotEqual(simulator.getAgentPosition(left), simulator.getAgentPosition(right))

    def test_agents_can_share_an_input_position_without_sharing_state(self):
        for use_setter in (False, True):
            with self.subTest(use_setter=use_setter):
                simulator = make_simulator()
                start = Vector2()
                first = simulator.addAgent(start)
                second = simulator.addAgent(Vector2(1.0, 0.0) if use_setter else start)
                if use_setter:
                    simulator.setAgentPosition(second, start)

                simulator.doStep()

                self.assertEqual(start, Vector2())
                self.assertNotEqual(simulator.getAgentPosition(first), simulator.getAgentPosition(second))

    def test_repeated_agent_positions_do_not_overflow_tree_recursion(self):
        simulator = make_simulator()
        for _ in range(1200):
            simulator.addAgent(Vector2(1.0, 1.0))

        simulator.kdTree_.buildAgentTree()
        simulator.agents_[0].computeNeighbors(simulator.kdTree_)

        self.assertEqual(simulator.getAgentNumAgentNeighbors(0), 3)

    def test_closed_obstacle_with_repeated_vertices_builds_correct_links(self):
        simulator = make_simulator()
        vertices = [Vector2(0.0, 0.0), Vector2(4.0, 0.0), Vector2(4.0, 4.0), Vector2(0.0, 4.0)]

        obstacle = simulator.addObstacle([vertices[0], *vertices, vertices[0]])
        simulator.processObstacles()

        self.assertEqual(obstacle, 0)
        self.assertEqual(len(simulator.obstacles_), 4)
        for i, vertex in enumerate(vertices):
            self.assertEqual(simulator.getObstacleVertex(i), vertex)
            self.assertEqual(simulator.getNextObstacleVertexNo(i), (i + 1) % len(vertices))
            self.assertEqual(simulator.getPrevObstacleVertexNo(i), (i - 1) % len(vertices))

    def test_invalid_obstacle_does_not_change_existing_obstacles(self):
        simulator = make_simulator()
        a = Vector2(0.0, 0.0)
        b = Vector2(4.0, 0.0)
        simulator.addObstacle([a, b])

        for vertices in ([a, a], [a, b, Vector2(float('nan'), 1.0)], [a, b, Vector2(1e-200, 0.0)]):
            with self.subTest(vertices=vertices):
                self.assertEqual(simulator.addObstacle(vertices), simulator.RVO_ERROR)
                self.assertEqual(len(simulator.obstacles_), 2)
                self.assertEqual(simulator.getNextObstacleVertexNo(1), 0)

    def test_obstacle_neighbor_getter_returns_vertex_number(self):
        simulator = make_simulator()
        agent = simulator.addAgent(Vector2(0.0, -1.0))
        obstacle = simulator.addObstacle([Vector2(-1.0, 0.0), Vector2(1.0, 0.0)])
        simulator.processObstacles()

        simulator.doStep()

        self.assertEqual(simulator.getAgentNumObstacleNeighbors(agent), 1)
        self.assertEqual(simulator.getAgentObstacleNeighbor(agent, 0), obstacle)
