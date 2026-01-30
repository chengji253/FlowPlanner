import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB
import copy
import math
from collections import Counter


class Flow_planner:

    def __init__(self, swarm, mapInfo):
        self.swarm = swarm
        self.mapInfo = mapInfo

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
            for idx, path in self.path_all.items():
                path_node = path['path_node']
                area_info_list = []
                length_sum = 0
                path_node_tuple = tuple(path_node)
                if path_node_tuple in self.path_area_dict:
                    area_result = self.path_area_dict[path_node_tuple]
                    self.path_all[idx]['area_info_list'] = area_result
                    continue

                for i in range(len(path_node) - 1):
                    node_1 = path_node[i]
                    node_2 = path_node[i+1]
                    node_name = str(node_1) + ',' + str(node_2)
                    if node_name not in self.mapInfo.edge_all_adj:
                        break

                    if 'area_info' not in self.mapInfo.edge_all_adj[node_name]:
                        print("node name=" + str(node_name))

                    area_info = self.mapInfo.edge_all_adj[node_name]['area_info']
                    for j in range(len(area_info)):
                        length_sum += area_info[j][1]
                        area_info_list.append(area_info[j])
                    if length_sum >= self.L_predictive:
                        break
                # The `area_info_list` list stores all areas traversed in `L_predictive`.
                # print(area_info_list)
                area_result = self.area_build(area_info_list)
                # print(area_result)
                self.path_all[idx]['area_info_list'] = area_result
                self.path_area_dict[path_node_tuple] = area_result
                self.area_store(area_result)

            self.area_set_list = []
            for i in range(self.time_horizon):
                area_set = set()
                for idx, value in self.path_all.items():
                    area_info_list = value['area_info_list']
                    area_n = area_info_list[i]
                    area_set.add(area_n)
                self.area_set_list.append(area_set)
            # print()
            # Here we construct a list self.area_to_path_info, which stores dictionaries.
            # The first dictionary represents all areas at the first time point.
            # Each dictionary contains a set mapping from area to path.
            self.area_to_path_info = [{} for _ in range(self.time_horizon)]
            # Loop through the entire path_all
            # Construct a map that directly maps area_id to corresponding path IDs
            for path_idx, value in self.path_all.items():
                area_info_list = value['area_info_list']
                # Loop through all time ranges and add them in sequence.
                for i in range(self.time_horizon):
                    area_n = area_info_list[i]
                    if area_n in self.area_to_path_info[i]:
                        self.area_to_path_info[i][area_n].add(path_idx)
                    else:
                        self.area_to_path_info[i][area_n] = set()
                        self.area_to_path_info[i][area_n].add(path_idx)

    def area_store(self, area_result):
        for i in range(len(area_result)):
            area_n = area_result[i]
            if area_n is not None:
                self.area_set_list[i].add(area_n)

    def area_build(self, area_info_list: list[tuple[int, int]]) -> list[int]:
        # Initial parameters
        time_horizon = self.time_horizon
        size_out = 10
        segments = []
        values = []
        current_end = 0
        # Start and end positions of the calculation segment
        for cell_value, length in area_info_list:
            start = current_end
            end = start + length
            segments.append([start, end])
            values.append(cell_value)
            current_end = end
        total_length = math.floor(current_end) + 1
        grid = [-1] * total_length
        for i, (start, end) in enumerate(segments):
            grid_start = math.floor(start * size_out)
            grid_end = math.floor(end * size_out)
            grid[grid_start:grid_end] = [values[i]] * (grid_end - grid_start)
        size_out = math.ceil(len(grid) / time_horizon)
        result = [None] * time_horizon
        # Calculate the principal elements for each time period
        for i in range(time_horizon):
            start_idx = i * size_out
            end_idx = min((i + 1) * size_out, len(grid))  
            segment = [x for x in grid[start_idx:end_idx] if x != -1]
            if segment:
                result[i] = Counter(segment).most_common(1)[0][0]
            else:
                result[i] = -1
        return result

    def init_area_info(self):
        # Initialize area information for different paths
        # k is the robot's idx
        self.number_of_k = self.swarm.robots_num

        # Information for all paths
        self.path_info = self.mapInfo.path_all

        # Information on all edges
        self.edge_info = self.mapInfo.edge_all_adj

        # All binary variables that require decision-making
        self.number_of_zkp = len(self.path_info)

        # In the first phase, each area occupies the zkp of those areas.
        self.zkp_area_list = None

        # Which ZKPs belong to the same aircraft? (This is to facilitate adding a limit of 1.)
        self.zkp_drone_list = [[] for _ in range(self.number_of_k)]

        # Path cost
        self.k_path_cost = []

        for key, value in self.path_info.items():
            path_cost = value['path_length']
            path_cost = round(path_cost, 2)
            if math.isnan(path_cost) or math.isinf(path_cost):
                path_cost = 99999999
            self.k_path_cost.append(path_cost)
            drone_idx = value['robot_idx']
            self.zkp_drone_list[drone_idx].append(key)

        self.shared_area = []
        for i in range(self.time_horizon):
            area_idx_list = []
            area_set_n = self.area_set_list[i]
            for area_ in area_set_n:
                area_idx_list.append(area_)
            self.shared_area.append(area_idx_list)


    def compute_num_on_area(self):
        # Calculate the number of robots in each area
        self.area_num = {}
        for i in range(self.swarm.robots_num):
            pos_n = self.swarm.pos_all[i]
            pos_idx = [int(pos_n[0] * self.swarm.resolution), int(pos_n[1] * self.swarm.resolution)]

            size_n = self.mapInfo.map_01.shape
            if 0 <= pos_idx[0] < size_n[0] and 0 <= pos_idx[1] < size_n[1]:
                cell_idx = self.mapInfo.area_map[pos_idx[0], pos_idx[1]]
                if cell_idx in self.area_num:
                    self.area_num[cell_idx] += 1
                else:
                    self.area_num[cell_idx] = 1

    def del_path_res(self):
        # Processing xkp results
        self.path_sel_res = []
        for i in range(len(self.zkp_res)):
            if abs(self.zkp_res[i] - 1) <= 0.001:
                self.path_sel_res.append(i)

    def position_allocation(self):
        desNode_to_robotId = {}
        # Find which robots belong to the same DES node
        for i in range(self.swarm.robots_num):
            des_node = self.swarm.des_path_node[i]
            des_n = des_node[0]
            if des_n in desNode_to_robotId:
                desNode_to_robotId[des_n].append(i)
            else:
                desNode_to_robotId[des_n] = []
                desNode_to_robotId[des_n].append(i)
        # Assign a current path position to these robots that belong to the same path node.
        for desNode, robot_id_list in desNode_to_robotId.items():
            if desNode not in self.mapInfo.node_all_adj:
                continue
            node_option_pos = self.mapInfo.node_all_adj[desNode]['node_option_pos']
            allocation_r = self.allocation_in_node(robot_id_list, node_option_pos)
            # print()
            # Assign subsequent path positions based on the principle of nearest distance.
            for i, pos_first in allocation_r.items():
                path_node = self.swarm.des_path_node[i]
                for idx in range(len(path_node) - 1):
                    if idx == 0:
                        self.swarm.des_path_pos[i][idx] = pos_first
                    else:
                        pos_r = None
                        dis_r = float('inf')
                        node_idx = path_node[idx]
                        pos_compare = copy.copy(self.swarm.des_path_pos[i][idx - 1])
                        node_option = self.mapInfo.node_all_adj[node_idx]['node_option_pos']
                        for pos_o in node_option:
                            dis = self.swarm.distance(pos_compare, pos_o)
                            if dis < dis_r:
                                pos_r = pos_o
                                dis_r = dis
                        self.swarm.des_path_pos[i][idx] = copy.copy(pos_r)

    def allocation_in_node(self, robot_id_list, node_option_pos):
        allocation = {}
        load_count = {pos: 0 for pos in node_option_pos}
        total_robots = len(robot_id_list)
        capacity_per_exit = total_robots / len(node_option_pos) if node_option_pos else 1
        beta = 0.5
        for robot_id in robot_id_list:
            robot_pos = self.swarm.pos_all[robot_id]
            min_cost = float('inf')
            best_pos = None
            for exit_pos in node_option_pos:
                distance = self.swarm.distance(robot_pos, exit_pos)
                current_load = load_count[exit_pos]
                cost = distance + beta * (current_load / capacity_per_exit)
                if cost < min_cost:
                    min_cost = cost
                    best_pos = exit_pos
            allocation[robot_id] = best_pos
            load_count[best_pos] += 1
        return allocation

    def path_node_selection(self):
        m = gp.Model("mip_path_allocation")
        m.setParam('TimeLimit', 2)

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

        total_queue_cost = gp.quicksum(queue_cost_sum[edge_idx] for edge_idx in range(number_of_predict_area))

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

        m.setParam('OutputFlag', 0)

        m.setObjective(obj, GRB.MINIMIZE)

        m.optimize()

        # print(f"Model status: {m.status}")
        # if m.status == gp.GRB.INFEASIBLE:
        #     print("Model is infeasible")
        #     m.computeIIS()
        #     m.write("infeasible.ilp")

        all_vars = m.getVars()

        try:
            # for v in m.getVars():
            #     print('%s %g' % (v.VarName, v.X))
            values = m.getAttr("X", all_vars)
            self.zkp_res = values[0:self.number_of_zkp]

            self.del_path_res()
            des_path_node = [[] for _ in range(self.number_of_k)]
            for path_idx in self.path_sel_res:
                path_node = self.path_info[path_idx]['path_node']
                robot_idx = self.path_info[path_idx]['robot_idx']
                des_path_node[robot_idx] = path_node
        except gp.GurobiError as e:
            print(f"An error occurred: {e}")
            des_path_node = []
        # values = m.getAttr("X", all_vars)
        # names = m.getAttr("VarName", all_vars)
        # print()
        return des_path_node
