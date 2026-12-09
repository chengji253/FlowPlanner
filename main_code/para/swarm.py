import math

if __package__ == "para":
    from map_info.scenario import ScenarioError, load_scenario
else:
    from ..map_info.scenario import ScenarioError, load_scenario


class Swarm:
    """Hold robot state in parallel lists indexed by the scenario's agent order."""

    def __init__(self, pic_name, *, robot_limit=None):
        self.pic_name = pic_name

        self.start_ave_pos = None
        self.goal_ave_pos = None

        self.previous_node = None
        self.current_node = None

        self.goal_cell = None
        self.current_cell = None

        self.goal_node = None
        self.start_node = None

        # The next node and position are the heads of the remaining paths.
        self.des_node = None
        self.des_pos = None

        self.des_path_node = None
        self.des_path_pos = None

        self.V_all = None
        self.v_max = None

        # Arrived robots no longer participate in planning or collision avoidance.
        self.robot_exist = None

        self.L_predictive = 15
        self.K_horizon = 3

        self.reach_dis_inter = 2
        self.reach_dis_goal = 3
        self.robot_radius = 0.4

        self.pic_time_gap = 10
        self.resolution = 1

        self.queue_cost_coefficient = [1, 1, 1]
        self.run_cost_coefficient = 0.01

        if robot_limit is not None and robot_limit < 1:
            raise ValueError("robot_limit must be positive.")
        starts, goals, _, _ = self.read_yaml_file()
        self._initial_positions = starts[:robot_limit]
        self.pos_all = [point.copy() for point in self._initial_positions]
        self.goal_pos = goals[:robot_limit]
        self.robots_num = len(self.pos_all)
        if self.robots_num == 0:
            raise ScenarioError(f"{self.pic_name}: expected at least one agent.")

    def set_start_goal_node(self, start_idx, goal_idx):
        self.start_node = [start_idx] * self.robots_num
        self.goal_node = [goal_idx] * self.robots_num
        self.current_node = [start_idx] * self.robots_num
        self.previous_node = [start_idx] * self.robots_num

    def para_set_planner_Other_planner(self):
        """Refresh position targets for external planners that only supply coordinates."""
        self.des_pos = [self.des_path_pos[robot_id][0] for robot_id in range(self.robots_num)]

    def refresh_waypoint_targets(self):
        """Set final waypoints to individual goals and refresh each current target."""
        for i in range(self.robots_num):
            self.des_path_pos[i][-1] = self.goal_pos[i]
        self.des_pos = [path[0] for path in self.des_path_pos]
        self.des_node = [path[0] for path in self.des_path_node]

    para_set_planner = refresh_waypoint_targets

    def del_des_path_first(self):
        """Advance every path with an intermediate waypoint still pending."""
        for robot_id in range(self.robots_num):
            self._discard_first_waypoint(robot_id)

    def update_state_idx(self, idx):
        """Record the reached node and advance the robot's target."""
        if self.des_node is None:
            self.current_node[idx] = self.goal_node[idx]
            return
        reached_node = self.des_node[idx]
        self.current_node[idx] = reached_node
        self.previous_node[idx] = reached_node
        self._discard_first_waypoint(idx)

    def _discard_first_waypoint(self, robot_id):
        node_path = self.des_path_node[robot_id]
        if len(node_path) <= 1:
            return
        position_path = self.des_path_pos[robot_id]
        del node_path[0]
        del position_path[0]
        if self.des_node is not None:
            self.des_node[robot_id] = node_path[0]
        if self.des_pos is not None:
            self.des_pos[robot_id] = position_path[0]

    def reached_waypoint(self, i, pos_i, simulator):
        """Check the target radius and mark the robot inactive at its goal."""
        target = self.des_pos[i]
        goal = self.goal_pos[i]
        is_goal = target[0] == goal[0] and target[1] == goal[1]
        radius = self.reach_dis_goal if is_goal else self.reach_dis_inter
        if not self.reach(pos_i, target, radius):
            return False
        if is_goal:
            self.mark_robot_arrived(i, simulator)
        return True

    judge_reach_des = reached_waypoint

    def mark_robot_arrived(self, i, simulator):
        agent = simulator.agents_[i]
        self.robot_exist[i] = False
        self.pos_all[i] = [agent.position_.x_, agent.position_.y_]
        self.V_all[i] = [0, 0]
        agent.agent_exist_ = False

    def judge_robot_all_exist(self):
        return all(x is False for x in self.robot_exist)

    def compute_ave_start_goal_pos(self):
        self.start_ave_pos = self.compute_ave_pos(self.pos_all)
        self.goal_ave_pos = self.compute_ave_pos(self.goal_pos)

    def compute_ave_pos(self, pos_list):
        sum_x = 0
        sum_y = 0
        for pos in pos_list:
            sum_x += pos[0]
            sum_y += pos[1]
        num = len(pos_list)
        return [sum_x / num, sum_y / num]

    def reach(self, p1, p2, bound=0.2):
        return self.distance(p1, p2) < bound

    def distance(self, pose1, pose2):
        return math.sqrt((pose1[0] - pose2[0]) ** 2 + (pose1[1] - pose2[1]) ** 2)

    def init_swarm(self, *, reset_positions=False):
        if reset_positions:
            self.pos_all = [point.copy() for point in self._initial_positions]
        self.des_path_node = None
        self.des_path_pos = None
        self.des_node = None
        self.des_pos = None
        self.robot_exist = [True] * self.robots_num
        self.V_all = [[0, 0] for _ in range(self.robots_num)]
        self.v_max = [5.0] * self.robots_num

    def read_yaml_file(self):
        self.scenario = load_scenario(self.pic_name)
        agents = self.scenario.get("agents", [])
        starts = [agent["start"].copy() for agent in agents]
        goals = [agent["goal"].copy() for agent in agents]
        map_data = self.scenario["map"]
        return starts, goals, map_data["dimensions"], map_data.get("obstacles", [])
