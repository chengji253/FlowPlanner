import argparse
import logging
import math
import tempfile
from datetime import datetime
from pathlib import Path

if __package__:
    from .ORCA.ORCA_Simulator import ORCA_Simulator
    from .ORCA.Vector2 import Vector2, abs as vector_length, absSq, normalize
    from .ORCA.plotPic import visualize_traj_dynamic
    from .flow_planner import flow_main
    from .map_info import map_info
    from .map_info.scenario import ScenarioError
    from .para import swarm
else:
    from ORCA.ORCA_Simulator import ORCA_Simulator
    from ORCA.Vector2 import Vector2, abs as vector_length, absSq, normalize
    from ORCA.plotPic import visualize_traj_dynamic
    from flow_planner import flow_main
    from map_info import map_info
    from map_info.scenario import ScenarioError
    from para import swarm


class Simu_ORCA_flow:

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

        self.swarm = swarm.Swarm(self.pic_name, robot_limit=robot_limit)
        self.resolution = self.swarm.resolution
        self.pic_time_gap = self.swarm.pic_time_gap

        self.reach_dis_goal = None
        self.reach_dis_inter = None

    def setup_scenario(self):
        self.reach_dis_inter = self.swarm.reach_dis_inter
        self.reach_dis_goal = self.swarm.reach_dis_goal
        self.simulator.setTimeStep(0.1)
        self.boundary = [[0, self.mapInfo.x_size], [0, self.mapInfo.y_size]]

        # neighborDist, maxNeighbors, timeHorizon, timeHorizonObst, radius, maxSpeed
        self.simulator.setAgentDefaults(3.0, 20, 5.0, 5.0, self.swarm.robot_radius, 5.0)

    def init_simulation_area_planner(self):
        self.simulator = ORCA_Simulator()
        self.steps_completed = 0
        self.output_dir = None
        self.swarm.init_swarm(reset_positions=self.area_flow_planner is not None)
        self.swarm.compute_ave_start_goal_pos()
        if self.save_plots:
            result_dir = Path("result")
            result_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = Path(tempfile.mkdtemp(prefix=f"test_flow_{timestamp}_", dir=result_dir))

        self.mapInfo = map_info.MapInfo(self.swarm, self.pic_name, self.resolution, scenario=self.swarm.scenario)
        self.mapInfo.init_main_yaml(plot_directory=self.output_dir)
        self.init_swarm_cell_node_state()

        self.setup_scenario()
        self.set_agents()
        self.set_obstacles()
        self.simulator.init_simulator()
        self.update_state()

        self.area_flow_planner = flow_main.Flow_planner(
            self.swarm, self.mapInfo, solver=self.solver, solver_time_limit=self.solver_time_limit
        )
        if not self.reached_goal():
            self.flow_area_planner_run()

    def flow_area_planner_run(self):
        self.area_flow_planner.global_scheduler_run()
        new_paths = self.area_flow_planner.des_path_node
        if self.swarm.des_path_node is None:
            if not new_paths:
                raise flow_main.PathSolverError("The initial path scheduler returned no solution.")
            missing = [i for i, path in enumerate(new_paths) if self.swarm.robot_exist[i] and not path]
            if missing:
                raise ScenarioError(
                    f"No initial path for {len(missing)} robot(s), including IDs {missing[:10]}."
                )
            self.swarm.des_path_node = [
                list(path) if path else [self.swarm.goal_node[i]] for i, path in enumerate(new_paths)
            ]
        elif any(new_paths):
            for i, path in enumerate(new_paths):
                if path:
                    self.swarm.des_path_node[i] = list(path)
        else:
            logging.warning("Path scheduler returned no new paths. Continuing with the current paths.")
            return

        self.set_center_pos()
        self.area_flow_planner.position_allocation()
        self.swarm.para_set_planner()

    def set_center_pos(self):
        des_path_pos = []
        for i in range(self.swarm.robots_num):
            path_node = self.swarm.des_path_node[i]
            pos_list = []
            for node in path_node:
                if node == self.swarm.goal_node[i]:
                    pos = self.swarm.goal_pos[i]
                elif node == self.swarm.start_node[i]:
                    pos = self.mapInfo.node_start_end[node]['pos']
                else:
                    pos = list(self.mapInfo.node_all_adj[node]['pos'])
                pos_list.append(pos)
            des_path_pos.append(pos_list)
        self.swarm.des_path_pos = des_path_pos

    def set_agents(self):
        goals = []
        for i in range(len(self.swarm.pos_all)):
            goals.append(Vector2(*self.swarm.goal_pos[i]))
            self.simulator.addAgent(Vector2(*self.swarm.pos_all[i]))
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
        for i, agent in enumerate(self.simulator.agents_):
            if not agent.agent_exist_:
                continue
            position = agent.position_
            goal = Vector2(*self.swarm.des_path_pos[i][0])
            if vector_length(goal - position) <= self.reach_dis_inter:
                self.swarm.update_state_idx(i)
                goal = Vector2(*self.swarm.des_path_pos[i][0])
            goal_vector = goal - position
            if absSq(goal_vector) > 1.0:
                goal_vector = normalize(goal_vector)
            self.simulator.setAgentPrefVelocity(i, goal_vector)

    def reached_goal(self):
        goals = self.simulator.goals_info
        for i, agent in enumerate(self.simulator.agents_):
            if agent.agent_exist_ and vector_length(agent.position_ - goals[i]) < self.reach_dis_goal:
                self.swarm.mark_robot_arrived(i, self.simulator)
        return not any(agent.agent_exist_ for agent in self.simulator.agents_)

    def update_state(self):
        x_size, y_size = self.mapInfo.map_all.shape
        for i, agent in enumerate(self.simulator.agents_):
            if not agent.agent_exist_:
                continue
            position = agent.position_
            self.swarm.pos_all[i] = [position.x_, position.y_]
            x = position.x_ * self.resolution
            y = position.y_ * self.resolution
            if 0 <= x < x_size and 0 <= y < y_size:
                cell_idx = self.mapInfo.map_all[int(x), int(y)]
                if cell_idx > 0:
                    self.swarm.current_cell[i] = int(cell_idx)

    def init_swarm_cell_node_state(self):
        self.swarm.current_cell = [self.mapInfo.start_cell] * self.swarm.robots_num
        self.swarm.goal_cell = [self.mapInfo.goal_cell] * self.swarm.robots_num
        self.swarm.set_start_goal_node(self.mapInfo.start_idx, self.mapInfo.end_idx)

    def main(self, max_steps=2000):
        stop_at = self.steps_completed + max_steps
        while not self.reached_goal() and self.steps_completed < stop_at:
            t = self.steps_completed + 1

            if self.save_plots and t % self.pic_time_gap == 0:
                print(f"t={t}")
                self.update_visualization(t)

            self.update_state()
            if t % 20 == 0:
                self.flow_area_planner_run()

            self.set_preferred_velocities()
            self.simulator.doStep()
            self.steps_completed = t

            for i, agent in enumerate(self.simulator.agents_):
                if not agent.agent_exist_:
                    continue
                pos_i = [agent.position_.x_, agent.position_.y_]
                if self.swarm.judge_reach_des(i, pos_i, self.simulator):
                    self.swarm.update_state_idx(i)
        if self.save_plots:
            self.update_visualization(self.steps_completed + 1)

        arrived = self.swarm.robots_num - sum(self.swarm.robot_exist)
        print(f"Reached goal: {arrived}/{self.swarm.robots_num} after {self.steps_completed} steps "
              f"({self.simulator.getGlobalTime():.1f} s simulated).")
        if self.output_dir is not None:
            print(f"Plots saved to {self.output_dir}")


def main():
    default_map = Path(__file__).resolve().parent / "map_yaml" / "map-500-1.yaml"
    parser = argparse.ArgumentParser(description="Run the FlowPlanner and ORCA simulation.")
    parser.add_argument("maps", type=Path, nargs="*", help="YAML maps (default: map-500-1.yaml)")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots and snapshots.")
    parser.add_argument("--robots", type=int, help="Use the first N agents in each map.")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per map (default: 2000).")
    parser.add_argument("--solver", choices=("highs", "gurobi"), default="highs",
                        help="Path selection solver (default: highs).")
    parser.add_argument("--solver-time-limit", type=float, default=2.0,
                        help="Solver time limit per scheduling call in seconds (default: 2).")
    args = parser.parse_args()
    if args.robots is not None and args.robots < 1:
        parser.error("--robots must be positive")
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    if not math.isfinite(args.solver_time_limit) or args.solver_time_limit <= 0:
        parser.error("--solver-time-limit must be positive and finite")

    for map_path in args.maps or [default_map]:
        print(f"\n========== Running map: {map_path} ==========")
        try:
            simulation = Simu_ORCA_flow(
                map_path, save_plots=not args.no_plots, robot_limit=args.robots,
                solver=args.solver, solver_time_limit=args.solver_time_limit,
            )
            simulation.init_simulation_area_planner()
            simulation.main(max_steps=args.max_steps)
        except (ScenarioError, flow_main.PathSolverError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
