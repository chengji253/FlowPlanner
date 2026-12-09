import copy
import logging
import math
from collections import Counter

logger = logging.getLogger(__name__)


class PathSolverError(RuntimeError):
    pass


class Flow_planner:

    def __init__(self, swarm, mapInfo, *, solver="highs", solver_time_limit=2.0):
        if solver not in ("highs", "gurobi"):
            raise ValueError(f"Unknown path solver: {solver}")
        if not math.isfinite(solver_time_limit) or solver_time_limit <= 0:
            raise ValueError("Solver time limit must be positive and finite.")
        self.swarm = swarm
        self.mapInfo = mapInfo
        self.solver = solver
        self.solver_time_limit = solver_time_limit

        self.number_of_robots = None

        self.number_of_zxp = None

        self.path_all = None

        # All areas traversed by the path within the predicted time range
        # Construct a double list
        # The first dimension is time, the second dimension is area
        self.area_in_time = None

        self.zkp_drone_list = None

        self.zkp_area_info = None

        # L_pre
        self.L_predictive = self.swarm.L_predictive
        # K_horizon
        self.time_horizon = self.swarm.K_horizon
        if self.time_horizon <= 0:
            raise ValueError("The prediction horizon must contain at least one slot.")

        self.path_area_dict = {}

        self.area_set_list = [set() for _ in range(self.time_horizon)]
        self.queue_cost_coefficient = self.swarm.queue_cost_coefficient
        self.run_cost_coefficient = self.swarm.run_cost_coefficient

        self.area_to_path_info = None
        self.area_num = None

        self.des_path_node = None

    def global_scheduler_run(self):
        # self.mapInfo.path_set_search()
        self.mapInfo.path_set_search_purning()
        self.path_all = self.mapInfo.path_all
        # print("len path all=" + str(len(self.path_all)))
        self.path_area_info()
        # print(self.area_set_list)
        self.init_area_info()
        self.compute_num_on_area()
        des_path_node = self.path_node_selection()
        self.des_path_node = des_path_node

    def path_area_info(self):
        self.area_set_list = [set() for _ in range(self.time_horizon)]
        self.area_to_path_info = [{} for _ in range(self.time_horizon)]

        for column, path in enumerate(self.path_all.values()):
            path_nodes = tuple(path['path_node'])
            if path_nodes not in self.path_area_dict:
                area_info_list = []
                length_sum = 0
                for start_node, end_node in zip(path_nodes, path_nodes[1:]):
                    edge_name = f"{start_node},{end_node}"
                    if edge_name not in self.mapInfo.edge_all_adj:
                        break

                    for area, length in self.mapInfo.edge_all_adj[edge_name]['area_info']:
                        area_info_list.append((area, length))
                        length_sum += length
                    if length_sum >= self.L_predictive:
                        break

                self.path_area_dict[path_nodes] = self.area_build(area_info_list)

            area_result = self.path_area_dict[path_nodes]
            path['area_info_list'] = area_result
            for slot, area in enumerate(area_result):
                paths_by_area = self.area_to_path_info[slot]
                if area not in paths_by_area:
                    paths_by_area[area] = set()
                    self.area_set_list[slot].add(area)
                paths_by_area[area].add(column)

    def area_build(self, area_info_list: list[tuple[int, float]]) -> list[int]:
        """Find the most frequent sampled area in each prediction slot."""
        runs = []
        distance = 0
        start = 0
        for area, length in area_info_list:
            if length < 0 or not math.isfinite(length):
                raise ValueError("Area segment lengths must be finite and nonnegative.")
            distance += length
            end = math.floor(distance * 10)
            if end > start and area != -1:
                runs.append((start, end, area))
            start = end

        # The dense grid was initially floor(distance) + 1 samples long, then
        # grew to fit the ten samples per unit covered by the segments.
        grid_size = max(math.floor(distance) + 1, start)
        horizon = self.time_horizon
        slot_size = (grid_size + horizon - 1) // horizon
        result = [-1] * horizon
        run_index = 0
        for slot in range(horizon):
            slot_start = slot * slot_size
            slot_end = slot_start + slot_size
            counts = Counter()
            while run_index < len(runs):
                run_start, run_end, area = runs[run_index]
                if run_start >= slot_end:
                    break
                counts[area] += min(run_end, slot_end) - max(run_start, slot_start)
                if run_end > slot_end:
                    break
                run_index += 1
            if counts:
                # The first area encountered wins when sampled counts tie.
                result[slot] = counts.most_common(1)[0][0]
        return result

    def init_area_info(self):
        # Initialize area information for different paths
        # k is the robot's idx
        self.number_of_k = self.swarm.robots_num

        # Information for all paths
        self.path_info = self.mapInfo.path_all
        self.path_columns = list(self.path_info.values())

        # Information on all edges
        self.edge_info = self.mapInfo.edge_all_adj

        # All binary variables that require decision-making
        self.number_of_zkp = len(self.path_columns)

        # In the first phase, each area occupies the zkp of those areas.
        self.zkp_area_list = None

        # Which ZKPs belong to the same aircraft? (This is to facilitate adding a limit of 1.)
        self.zkp_drone_list = [[] for _ in range(self.number_of_k)]

        # Path cost
        self.k_path_cost = []

        for column, path in enumerate(self.path_columns):
            path_cost = path['path_length']
            path_cost = round(path_cost, 2)
            if math.isnan(path_cost) or math.isinf(path_cost):
                path_cost = 99999999
            self.k_path_cost.append(path_cost)
            self.zkp_drone_list[path['robot_idx']].append(column)

        self.shared_area = [list(areas) for areas in self.area_set_list]

    def compute_num_on_area(self):
        # Calculate the number of robots in each area
        self.area_num = {}
        area_map = self.mapInfo.area_map
        x_size, y_size = area_map.shape
        for i in range(self.swarm.robots_num):
            if not self.swarm.robot_exist[i]:
                continue

            position = self.swarm.pos_all[i]
            x = position[0] * self.swarm.resolution
            y = position[1] * self.swarm.resolution
            if 0 <= x < x_size and 0 <= y < y_size:
                area = area_map[int(x), int(y)]
                self.area_num[area] = self.area_num.get(area, 0) + 1

    def position_allocation(self):
        robots_by_node = {}
        for i in range(self.swarm.robots_num):
            if not self.swarm.robot_exist[i]:
                continue
            path = self.swarm.des_path_node[i]
            if path:
                robots_by_node.setdefault(path[0], []).append(i)

        nodes = self.mapInfo.node_all_adj
        for first_node, robot_ids in robots_by_node.items():
            first_options = nodes.get(first_node, {}).get('node_option_pos', ())
            first_positions = self.allocation_in_node(robot_ids, first_options)
            for i in robot_ids:
                path = self.swarm.des_path_node[i]
                positions = self.swarm.des_path_pos[i]
                if len(path) > 1 and i in first_positions:
                    positions[0] = copy.copy(first_positions[i])
                for idx, node in enumerate(path[1:-1], start=1):
                    options = nodes.get(node, {}).get('node_option_pos', ())
                    if options:
                        previous_position = positions[idx - 1]
                        nearest = min(options, key=lambda pos: self.swarm.distance(previous_position, pos))
                        positions[idx] = copy.copy(nearest)

    def allocation_in_node(self, robot_id_list, node_option_pos):
        if not robot_id_list or not node_option_pos:
            return {}

        allocation = {}
        options = [(pos, tuple(pos)) for pos in node_option_pos]
        load_count = {key: 0 for _, key in options}
        capacity_per_exit = len(robot_id_list) / len(options)
        beta = 0.5
        for robot_id in robot_id_list:
            robot_pos = self.swarm.pos_all[robot_id]
            position, key = min(
                options,
                key=lambda option: self.swarm.distance(robot_pos, option[0])
                + beta * (load_count[option[1]] / capacity_per_exit),
            )
            allocation[robot_id] = position
            load_count[key] += 1
        return allocation

    def path_node_selection(self):
        weights = list(self.queue_cost_coefficient[:self.time_horizon])
        weights.extend([1] * (self.time_horizon - len(weights)))
        if self.solver == "gurobi":
            self.zkp_res = self._select_with_gurobi(weights)
            if self.zkp_res is None:
                self.zkp_res = []
                self.path_sel_res = []
                return []
            self.path_sel_res = [index for index, value in enumerate(self.zkp_res) if abs(value - 1) <= 0.001]
        else:
            from .highs_solver import solve_path_selection

            if any(not math.isfinite(weight) or weight < 0 for weight in (*weights, self.run_cost_coefficient)):
                raise PathSolverError("HiGHS requires finite, nonnegative path and queue weights.")
            areas = [path['area_info_list'] for path in self.path_columns]
            costs = [self.run_cost_coefficient * length for length in self.k_path_cost]
            selected = set(solve_path_selection(
                self.zkp_drone_list, costs, areas, self.area_num, self.mapInfo.area_capacity,
                weights, self.solver_time_limit,
            ))
            self.path_sel_res = sorted(selected)
            self.zkp_res = [int(index in selected) for index in range(self.number_of_zkp)]

        des_path_node = [[] for _ in range(self.number_of_k)]
        for column in self.path_sel_res:
            path = self.path_columns[column]
            des_path_node[path['robot_idx']] = path['path_node']
        return des_path_node

    def _select_with_gurobi(self, queue_weights):
        try:
            import gurobipy as gp
        except ImportError as error:
            raise PathSolverError("Install gurobipy to use --solver gurobi.") from error

        GRB = gp.GRB
        m = gp.Model("mip_path_allocation")
        m.setParam('OutputFlag', 0)
        m.setParam('TimeLimit', self.solver_time_limit)

        m.params.NonConvex = 2

        zkp_li = list(range(self.number_of_zkp))

        # Building the number of robots k_li
        k_li = list(range(self.number_of_k))

        # k The number of drones assigned to the path. gp.GRB.CONTINUOUS
        z_k_p = m.addVars(zkp_li, vtype=gp.GRB.BINARY, name="z_k_p")

        zkp_sum = m.addVars(k_li, name="zkp_sum")

        run_cost_sum = m.addVar(name="run_cost")

        # Predicted area length
        number_of_predict_area = self.time_horizon  

        # Initialize a list to store the sum of each edge region and a list to store the queue cost.
        area_sum = []
        queue_cost_area = []
        queue_cost_sum = []

        # Create variables for each predicted area
        for predict_idx in range(number_of_predict_area):
            num_areas = len(self.shared_area[predict_idx])  # Number of regions on this edge
            area_sum.append(m.addVars(num_areas, name=f"area_sum_{predict_idx}"))
            queue_cost_area.append(m.addVars(num_areas, name=f"queue_cost_area_{predict_idx}"))
            queue_cost_sum.append(m.addVar(name=f"queue_cost_sum_{predict_idx}"))

        # Calculate the area_sum and queue_cost_area for each edge.
        for predict_idx in range(number_of_predict_area):
            num_areas = len(self.shared_area[predict_idx])
            # Find the paths in z_k_p that pass through the current edge and sum them up
            for shared_i in range(num_areas):
                area_idx_n = self.shared_area[predict_idx][shared_i]
                path_idx_set = self.area_to_path_info[predict_idx][area_idx_n]
                zkp_shared_idx = list(path_idx_set)
                m.addConstr(area_sum[predict_idx][shared_i] == gp.quicksum(z_k_p[idx] for idx in zkp_shared_idx))

            # Calculate queuing costs
            for shared_i in range(num_areas):
                area_idx_n = self.shared_area[predict_idx][shared_i]
                if area_idx_n == -1:
                    m.addConstr(queue_cost_area[predict_idx][shared_i] == 0)
                else:
                    capacity_n = self.mapInfo.area_capacity[area_idx_n]
                    if capacity_n <= 0:
                        print(f"capacity_n <= 0 error for edge {predict_idx}, area {area_idx_n}!")
                    current_num_area = self.area_num.get(area_idx_n, 0)

                    total_load = current_num_area + area_sum[predict_idx][shared_i]

                    # Create a new overflow variable: overflow = max(total_load - capacity, 0)
                    overflow = m.addVar(lb=0, name=f"overflow_{predict_idx}_{shared_i}")
                    m.addConstr(overflow >= total_load - capacity_n)
                    m.addConstr(overflow >= 0)

                    # Cost is overflow^2 / capacity^2
                    norm_factor = capacity_n * capacity_n if capacity_n > 0 else 1  # Avoid dividing by 0
                    m.addConstr(queue_cost_area[predict_idx][shared_i] == (overflow * overflow) / norm_factor)

            # Sum the costs of all queues on the current edge
            m.addConstr(queue_cost_sum[predict_idx] == gp.quicksum(queue_cost_area[predict_idx][shared_i]
                                                                for shared_i in range(num_areas)))

        total_queue_cost = gp.quicksum(weight * cost for weight, cost in zip(queue_weights, queue_cost_sum))

        # Add robot constraints: Only one path can be selected at a time.
        for k_i in range(self.number_of_k):
            zkp_list = self.zkp_drone_list[k_i]
            m.addConstr(zkp_sum[k_i] == gp.quicksum(z_k_p[idx] for idx in zkp_list))
        for k_i in range(self.number_of_k):
            zkp_list = self.zkp_drone_list[k_i]
            if len(zkp_list) != 0:
                m.addConstr(zkp_sum[k_i] == 1)

        # Calculate the cost of all paths
        m.addConstr(run_cost_sum == gp.quicksum(z_k_p[idx] * self.k_path_cost[idx] for idx in range(self.number_of_zkp)))

        obj = m.addVar(name="obj")

        m.addConstr(obj == total_queue_cost
                    + self.run_cost_coefficient * run_cost_sum)

        m.setObjective(obj, GRB.MINIMIZE)

        try:
            m.optimize()
            if m.SolCount == 0:
                logger.warning("Gurobi produced no path assignment (status %s)", m.Status)
                return None
            values = m.getAttr(GRB.Attr.X, z_k_p)
            return [values[idx] for idx in zkp_li]
        except gp.GurobiError as error:
            if error.errno == GRB.Error.SIZE_LIMIT_EXCEEDED:
                raise PathSolverError(
                    "The model exceeds the Gurobi license limit. "
                    "Use --solver highs or configure a full Gurobi license."
                ) from error
            raise
        finally:
            m.dispose()
