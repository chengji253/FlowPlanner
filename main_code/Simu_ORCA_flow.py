import argparse
from datetime import datetime
import logging
import math
from pathlib import Path
import tempfile

if __package__:
    from .ORCA.ORCA_Simulator import ORCA_Simulator
    from .ORCA.Vector2 import Vector2, abs as vector_length, absSq, normalize
    from .ORCA.plotPic import visualize_traj_dynamic
    from .flow_planner.flow_main import FlowPlanner, PathSolverError
    from .map_info.map_info import MapInfo
    from .map_info.scenario import ScenarioError
    from .para.swarm import Swarm
else:
    from ORCA.ORCA_Simulator import ORCA_Simulator
    from ORCA.Vector2 import Vector2, abs as vector_length, absSq, normalize
    from ORCA.plotPic import visualize_traj_dynamic
    from flow_planner.flow_main import FlowPlanner, PathSolverError
    from map_info.map_info import MapInfo
    from map_info.scenario import ScenarioError
    from para.swarm import Swarm


TIME_STEP_SECONDS = 0.1
REPLAN_INTERVAL_STEPS = 20
DEFAULT_MAX_STEPS = 2000


class FlowSimulation:
    """Run FlowPlanner scheduling and ORCA movement on a YAML scenario."""

    def __init__(self, pic_name, *, save_plots=True, robot_limit=None, solver="highs", solver_time_limit=2.0):
        self.pic_name = pic_name
        self.save_plots = save_plots
        self.output_dir = None
        self.solver = solver
        self.solver_time_limit = solver_time_limit
        self.steps_completed = 0

        self.simulator = ORCA_Simulator()
        self.boundary = None

        self.area_flow_planner = None
        self.mapInfo = None

        self.swarm = Swarm(self.pic_name, robot_limit=robot_limit)
        self.resolution = self.swarm.resolution
        self.pic_time_gap = self.swarm.pic_time_gap

        self.reach_dis_goal = None
        self.reach_dis_inter = None

    def setup_scenario(self):
        self.reach_dis_inter = self.swarm.reach_dis_inter
        self.reach_dis_goal = self.swarm.reach_dis_goal
        self.simulator.setTimeStep(TIME_STEP_SECONDS)
        self.boundary = [[0, self.mapInfo.x_size], [0, self.mapInfo.y_size]]

        self.simulator.setAgentDefaults(
            neighborDist=3.0,
            maxNeighbors=20,
            timeHorizon=5.0,
            timeHorizonObst=5.0,
            radius=self.swarm.robot_radius,
            maxSpeed=5.0,
        )

    def initialize(self):
        """Prepare the map, reset ORCA, and assign the first set of paths."""
        self.simulator = ORCA_Simulator()
        self.steps_completed = 0
        self.swarm.init_swarm(reset_positions=self.area_flow_planner is not None)
        self.swarm.compute_ave_start_goal_pos()
        self.output_dir = self._create_plot_directory() if self.save_plots else None

        self.mapInfo = MapInfo(self.swarm, self.pic_name, self.resolution, scenario=self.swarm.scenario)
        self.mapInfo.init_main_yaml(plot_directory=self.output_dir)
        self.init_swarm_cell_node_state()

        self.setup_scenario()
        self.set_agents()
        self.set_obstacles()
        self.simulator.init_simulator()
        self.update_state()

        self.area_flow_planner = FlowPlanner(
            self.swarm, self.mapInfo, solver=self.solver, solver_time_limit=self.solver_time_limit
        )
        if not self.reached_goal():
            self.flow_area_planner_run()

    @staticmethod
    def _create_plot_directory():
        result_dir = Path("result")
        result_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(tempfile.mkdtemp(prefix=f"test_flow_{timestamp}_", dir=result_dir))

    def flow_area_planner_run(self):
        """Update the active paths, retaining an existing path when no replacement is available."""
        planner = self.area_flow_planner
        swarm = self.swarm
        planner.global_scheduler_run()
        new_paths = planner.des_path_node
        if swarm.des_path_node is None:
            if not new_paths:
                raise PathSolverError("The initial path scheduler returned no solution.")
            missing = [robot_id for robot_id, path in enumerate(new_paths) if swarm.robot_exist[robot_id] and not path]
            if missing:
                raise ScenarioError(
                    f"No initial path for {len(missing)} robot(s), including IDs {missing[:10]}."
                )
            swarm.des_path_node = [
                list(path) if path else [swarm.goal_node[robot_id]]
                for robot_id, path in enumerate(new_paths)
            ]
        elif any(new_paths):
            for robot_id, path in enumerate(new_paths):
                if path:
                    swarm.des_path_node[robot_id] = list(path)
        else:
            logging.warning("Path scheduler returned no new paths. Continuing with the current paths.")
            return

        self.set_center_pos()
        planner.position_allocation()
        swarm.refresh_waypoint_targets()

    def set_center_pos(self):
        """Map node paths to waypoint centers before choosing crossing positions."""
        swarm = self.swarm
        map_info = self.mapInfo
        paths = []
        for robot_id in range(swarm.robots_num):
            waypoints = []
            for node in swarm.des_path_node[robot_id]:
                if node == swarm.goal_node[robot_id]:
                    position = swarm.goal_pos[robot_id]
                elif node == swarm.start_node[robot_id]:
                    position = map_info.node_start_end[node]['pos']
                else:
                    position = list(map_info.node_all_adj[node]['pos'])
                waypoints.append(position)
            paths.append(waypoints)
        swarm.des_path_pos = paths

    def set_agents(self):
        goals = []
        for robot_id, position in enumerate(self.swarm.pos_all):
            goals.append(Vector2(*self.swarm.goal_pos[robot_id]))
            self.simulator.addAgent(Vector2(*position))
        self.simulator.goals_info = goals

    def set_obstacles(self):
        for index, vertices in enumerate(self.mapInfo.obs_vertices):
            obstacle = [Vector2(*vertex) for vertex in vertices]
            if self.simulator.addObstacle(obstacle) == self.simulator.RVO_ERROR:
                raise ScenarioError(f"{self.pic_name}: map.obs_vertices[{index}] has invalid obstacle geometry.")
            self.simulator.obs_info.append(obstacle)
        self.simulator.obs_info_deal()
        self.simulator.processObstacles()

    def update_visualization(self, t):
        name = self.output_dir / f"snap{t}.png"
        visualize_traj_dynamic(self.simulator.agents_, self.simulator.obs_info, self.simulator.goals_info,
                               self.boundary, name, self.swarm, self.simulator.getGlobalTime())

    def set_preferred_velocities(self):
        for robot_id, agent in enumerate(self.simulator.agents_):
            if not agent.agent_exist_:
                continue
            position = agent.position_
            direction = Vector2(*self.swarm.des_path_pos[robot_id][0]) - position
            if vector_length(direction) <= self.reach_dis_inter:
                self.swarm.update_state_idx(robot_id)
                direction = Vector2(*self.swarm.des_path_pos[robot_id][0]) - position
            if absSq(direction) > 1.0:
                direction = normalize(direction)
            self.simulator.setAgentPrefVelocity(robot_id, direction)

    def reached_goal(self):
        """Mark new arrivals and report whether every agent has arrived."""
        goals = self.simulator.goals_info
        for i, agent in enumerate(self.simulator.agents_):
            if agent.agent_exist_ and vector_length(agent.position_ - goals[i]) < self.reach_dis_goal:
                self.swarm.mark_robot_arrived(i, self.simulator)
        return not any(agent.agent_exist_ for agent in self.simulator.agents_)

    def update_state(self):
        cell_map = self.mapInfo.map_all
        x_size, y_size = cell_map.shape
        for robot_id, agent in enumerate(self.simulator.agents_):
            if not agent.agent_exist_:
                continue
            position = agent.position_
            self.swarm.pos_all[robot_id] = [position.x_, position.y_]
            x = position.x_ * self.resolution
            y = position.y_ * self.resolution
            if 0 <= x < x_size and 0 <= y < y_size:
                cell_idx = cell_map[int(x), int(y)]
                if cell_idx > 0:
                    self.swarm.current_cell[robot_id] = int(cell_idx)

    def init_swarm_cell_node_state(self):
        self.swarm.current_cell = [self.mapInfo.start_cell] * self.swarm.robots_num
        self.swarm.goal_cell = [self.mapInfo.goal_cell] * self.swarm.robots_num
        self.swarm.set_start_goal_node(self.mapInfo.start_idx, self.mapInfo.end_idx)

    def _step(self):
        step = self.steps_completed + 1
        # Use the pre-step state for snapshots and for planning at this step.
        if self.save_plots and step % self.pic_time_gap == 0:
            print(f"t={step}")
            self.update_visualization(step)

        self.update_state()
        if step % REPLAN_INTERVAL_STEPS == 0:
            self.flow_area_planner_run()

        self.set_preferred_velocities()
        self.simulator.doStep()
        self.steps_completed = step

        for robot_id, agent in enumerate(self.simulator.agents_):
            if agent.agent_exist_:
                position = [agent.position_.x_, agent.position_.y_]
                if self.swarm.reached_waypoint(robot_id, position, self.simulator):
                    self.swarm.update_state_idx(robot_id)

    def run(self, max_steps=DEFAULT_MAX_STEPS):
        """Advance up to max_steps additional steps, stopping when all robots arrive."""
        stop_at = self.steps_completed + max_steps
        while not self.reached_goal() and self.steps_completed < stop_at:
            self._step()
        if self.save_plots:
            self.update_visualization(self.steps_completed + 1)

        arrived = self.swarm.robots_num - sum(self.swarm.robot_exist)
        print(f"Reached goal: {arrived}/{self.swarm.robots_num} after {self.steps_completed} steps "
              f"({self.simulator.getGlobalTime():.1f} s simulated).")
        if self.output_dir is not None:
            print(f"Plots saved to {self.output_dir}")

    # Keep the original entry points for existing experiment scripts.
    init_simulation_area_planner = initialize
    main = run


Simu_ORCA_flow = FlowSimulation


def main(argv=None):
    default_map = Path(__file__).resolve().parent / "map_yaml" / "map-500-1.yaml"
    parser = argparse.ArgumentParser(description="Run the FlowPlanner and ORCA simulation.")
    parser.add_argument("maps", type=Path, nargs="*", help="YAML maps (default: map-500-1.yaml)")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots and snapshots.")
    parser.add_argument("--robots", type=int, help="Use the first N agents in each map.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS,
                        help="Step limit per map (default: %(default)s).")
    parser.add_argument("--solver", choices=("highs", "gurobi"), default="highs",
                        help="Path selection solver (default: highs).")
    parser.add_argument("--solver-time-limit", type=float, default=2.0,
                        help="Solver time limit per scheduling call in seconds (default: 2).")
    args = parser.parse_args(argv)
    if args.robots is not None and args.robots < 1:
        parser.error("--robots must be positive")
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    if not math.isfinite(args.solver_time_limit) or args.solver_time_limit <= 0:
        parser.error("--solver-time-limit must be positive and finite")

    for map_path in args.maps or [default_map]:
        print(f"\n========== Running map: {map_path} ==========")
        try:
            simulation = FlowSimulation(
                map_path, save_plots=not args.no_plots, robot_limit=args.robots,
                solver=args.solver, solver_time_limit=args.solver_time_limit,
            )
            simulation.initialize()
            simulation.run(max_steps=args.max_steps)
        except (ScenarioError, PathSolverError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
