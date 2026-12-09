import copy
import logging
import math
from collections import Counter

logger = logging.getLogger(__name__)


class PathSolverError(RuntimeError):
    """The requested path solver is unavailable or cannot solve the model."""


class FlowPlanner:
    """Build a congestion-aware path assignment and allocate robot waypoints."""

    def __init__(self, swarm, mapInfo, *, solver="highs", solver_time_limit=2.0):
        if solver not in ("highs", "gurobi"):
            raise ValueError(f"Unknown path solver: {solver}")
        if not math.isfinite(solver_time_limit) or solver_time_limit <= 0:
            raise ValueError("Solver time limit must be positive and finite.")
        self.swarm = swarm
        self.mapInfo = mapInfo
        self.solver = solver
        self.solver_time_limit = solver_time_limit

        self.path_all = None
        self.zkp_drone_list = None

        self.L_predictive = self.swarm.L_predictive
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
        """Predict occupancy for the current candidate paths and select one per robot."""
        self.mapInfo.path_set_search_purning()
        self.path_all = self.mapInfo.path_all
        self.path_area_info()
        self.init_area_info()
        self.compute_num_on_area()
        self.des_path_node = self.path_node_selection()

    def path_area_info(self):
        """Index the paths by their predicted area in each slot."""
        self.area_set_list = [set() for _ in range(self.time_horizon)]
        self.area_to_path_info = [{} for _ in range(self.time_horizon)]

        for column, path in enumerate(self.path_all.values()):
            path_nodes = tuple(path['path_node'])
            if path_nodes not in self.path_area_dict:
                segments = self._prediction_segments(path_nodes)
                self.path_area_dict[path_nodes] = self.area_build(segments)

            predicted_areas = self.path_area_dict[path_nodes]
            path['area_info_list'] = predicted_areas
            for slot, area in enumerate(predicted_areas):
                paths_by_area = self.area_to_path_info[slot]
                if area not in paths_by_area:
                    paths_by_area[area] = set()
                    self.area_set_list[slot].add(area)
                paths_by_area[area].add(column)

    def _prediction_segments(self, path_nodes):
        """Collect complete edges up to the first one that reaches the prediction distance."""
        edges = self.mapInfo.edge_all_adj
        segments = []
        distance = 0
        for start_node, end_node in zip(path_nodes, path_nodes[1:]):
            edge_name = f"{start_node},{end_node}"
            if edge_name not in edges:
                break
            for area, length in edges[edge_name]['area_info']:
                segments.append((area, length))
                distance += length
            if distance >= self.L_predictive:
                break
        return segments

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
        """Associate each model column and its travel cost with a robot."""
        self.number_of_k = self.swarm.robots_num
        self.path_info = self.mapInfo.path_all
        self.path_columns = list(self.path_info.values())
        self.edge_info = self.mapInfo.edge_all_adj
        self.number_of_zkp = len(self.path_columns)

        self.zkp_drone_list = [[] for _ in range(self.number_of_k)]
        self.k_path_cost = []

        for column, path in enumerate(self.path_columns):
            path_cost = round(path['path_length'], 2)
            if not math.isfinite(path_cost):
                path_cost = 99999999
            self.k_path_cost.append(path_cost)
            self.zkp_drone_list[path['robot_idx']].append(column)

        self.shared_area = [list(areas) for areas in self.area_set_list]

    def compute_num_on_area(self):
        """Count active robots in each area of the current map."""
        self.area_num = {}
        area_map = self.mapInfo.area_map
        x_size, y_size = area_map.shape
        for robot_id in range(self.swarm.robots_num):
            if not self.swarm.robot_exist[robot_id]:
                continue

            position = self.swarm.pos_all[robot_id]
            x = position[0] * self.swarm.resolution
            y = position[1] * self.swarm.resolution
            if 0 <= x < x_size and 0 <= y < y_size:
                area = area_map[int(x), int(y)]
                self.area_num[area] = self.area_num.get(area, 0) + 1

    def position_allocation(self):
        """Balance the first waypoints and connect the remaining ones by proximity."""
        robots_by_node = {}
        for robot_id in range(self.swarm.robots_num):
            if not self.swarm.robot_exist[robot_id]:
                continue
            path = self.swarm.des_path_node[robot_id]
            if path:
                robots_by_node.setdefault(path[0], []).append(robot_id)

        nodes = self.mapInfo.node_all_adj
        for first_node, robot_ids in robots_by_node.items():
            first_options = nodes.get(first_node, {}).get('node_option_pos', ())
            first_positions = self.allocation_in_node(robot_ids, first_options)
            for robot_id in robot_ids:
                path = self.swarm.des_path_node[robot_id]
                positions = self.swarm.des_path_pos[robot_id]
                if len(path) > 1 and robot_id in first_positions:
                    positions[0] = copy.copy(first_positions[robot_id])
                for waypoint_index, node in enumerate(path[1:-1], start=1):
                    options = nodes.get(node, {}).get('node_option_pos', ())
                    if options:
                        previous_position = positions[waypoint_index - 1]
                        nearest = min(options, key=lambda pos: self.swarm.distance(previous_position, pos))
                        positions[waypoint_index] = copy.copy(nearest)

    def allocation_in_node(self, robot_id_list, node_option_pos):
        """Assign each robot an exit by distance and the load already assigned there."""
        if not robot_id_list or not node_option_pos:
            return {}

        allocation = {}
        options = [(pos, tuple(pos)) for pos in node_option_pos]
        load_count = {key: 0 for _, key in options}
        capacity_per_exit = len(robot_id_list) / len(options)
        exit_load_weight = 0.5
        for robot_id in robot_id_list:
            robot_pos = self.swarm.pos_all[robot_id]
            position, key = min(
                options,
                key=lambda option: self.swarm.distance(robot_pos, option[0])
                + exit_load_weight * (load_count[option[1]] / capacity_per_exit),
            )
            allocation[robot_id] = position
            load_count[key] += 1
        return allocation

    def path_node_selection(self):
        """Solve the current path selection model and return routes indexed by robot."""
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
            selected = set(self._select_with_highs(weights))
            self.path_sel_res = sorted(selected)
            self.zkp_res = [int(index in selected) for index in range(self.number_of_zkp)]

        des_path_node = [[] for _ in range(self.number_of_k)]
        for column in self.path_sel_res:
            path = self.path_columns[column]
            des_path_node[path['robot_idx']] = path['path_node']
        return des_path_node

    def _select_with_highs(self, queue_weights):
        from .highs_solver import solve_path_selection

        if any(not math.isfinite(weight) or weight < 0 for weight in (*queue_weights, self.run_cost_coefficient)):
            raise PathSolverError("HiGHS requires finite, nonnegative path and queue weights.")
        predicted_areas = [path['area_info_list'] for path in self.path_columns]
        travel_costs = [self.run_cost_coefficient * length for length in self.k_path_cost]
        return solve_path_selection(
            self.zkp_drone_list,
            travel_costs,
            predicted_areas,
            self.area_num,
            self.mapInfo.area_capacity,
            queue_weights,
            self.solver_time_limit,
        )

    def _select_with_gurobi(self, queue_weights):
        try:
            import gurobipy as gp
        except ImportError as error:
            raise PathSolverError("Install gurobipy to use --solver gurobi.") from error

        try:
            with gp.Model("mip_path_allocation") as model:
                model.setParam("OutputFlag", 0)
                model.setParam("TimeLimit", self.solver_time_limit)
                model.params.NonConvex = 2
                path_vars = self._build_gurobi_model(model, gp, queue_weights)

                model.optimize()
                if model.SolCount == 0:
                    logger.warning("Gurobi produced no path assignment (status %s)", model.Status)
                    return None
                values = model.getAttr(gp.GRB.Attr.X, path_vars)
                return [values[column] for column in range(self.number_of_zkp)]
        except gp.GurobiError as error:
            if error.errno == gp.GRB.Error.SIZE_LIMIT_EXCEEDED:
                raise PathSolverError(
                    "The model exceeds the Gurobi license limit. "
                    "Use --solver highs or configure a full Gurobi license."
                ) from error
            raise

    def _build_gurobi_model(self, model, gp, queue_weights):
        """Build the original quadratic path selection model."""
        columns = range(self.number_of_zkp)
        robot_ids = range(self.number_of_k)
        path_vars = model.addVars(columns, vtype=gp.GRB.BINARY, name="z_k_p")
        paths_per_robot = model.addVars(robot_ids, name="zkp_sum")
        travel_cost = model.addVar(name="run_cost")
        queue_cost = self._add_gurobi_queue_constraints(model, gp, path_vars, queue_weights)

        for robot_id in robot_ids:
            choices = self.zkp_drone_list[robot_id]
            model.addConstr(paths_per_robot[robot_id] == gp.quicksum(path_vars[column] for column in choices))
        for robot_id in robot_ids:
            if self.zkp_drone_list[robot_id]:
                model.addConstr(paths_per_robot[robot_id] == 1)

        model.addConstr(travel_cost == gp.quicksum(path_vars[column] * self.k_path_cost[column] for column in columns))
        objective = model.addVar(name="obj")
        model.addConstr(objective == queue_cost + self.run_cost_coefficient * travel_cost)
        model.setObjective(objective, gp.GRB.MINIMIZE)
        return path_vars

    def _add_gurobi_queue_constraints(self, model, gp, path_vars, queue_weights):
        """Return the weighted congestion cost expression for all prediction slots."""
        slot_variables = []
        for slot in range(self.time_horizon):
            area_count = len(self.shared_area[slot])
            arrivals = model.addVars(area_count, name=f"area_sum_{slot}")
            area_costs = model.addVars(area_count, name=f"queue_cost_area_{slot}")
            slot_cost = model.addVar(name=f"queue_cost_sum_{slot}")
            slot_variables.append((arrivals, area_costs, slot_cost))

        for slot, (arrivals, area_costs, slot_cost) in enumerate(slot_variables):
            areas = self.shared_area[slot]
            for area_index, area in enumerate(areas):
                columns = self.area_to_path_info[slot][area]
                model.addConstr(arrivals[area_index] == gp.quicksum(path_vars[column] for column in columns))

            for area_index, area in enumerate(areas):
                if area == -1:
                    model.addConstr(area_costs[area_index] == 0)
                    continue

                capacity = self.mapInfo.area_capacity[area]
                if capacity <= 0:
                    print(f"capacity_n <= 0 error for edge {slot}, area {area}!")
                total_load = self.area_num.get(area, 0) + arrivals[area_index]
                overflow = model.addVar(lb=0, name=f"overflow_{slot}_{area_index}")
                model.addConstr(overflow >= total_load - capacity)
                model.addConstr(overflow >= 0)
                normalization = capacity * capacity if capacity > 0 else 1
                model.addConstr(area_costs[area_index] == (overflow * overflow) / normalization)

            model.addConstr(slot_cost == gp.quicksum(area_costs[index] for index in range(len(areas))))

        return gp.quicksum(weight * slot_cost for weight, (_, _, slot_cost) in zip(queue_weights, slot_variables))


# Keep imports from earlier versions of the simulation working.
Flow_planner = FlowPlanner
