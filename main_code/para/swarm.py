import logging
import numpy as np
import copy
import math
import yaml
import os


class Swarm:

    def __init__(self, pic_name):

        self.pic_name = pic_name
        self.robots_num = None
        self.pos_all = None
        self.goal_pos = None

        self.start_ave_pos = None
        self.goal_ave_pos = None

        self.previous_node = None
        self.current_node = None

        self.goal_cell = None
        self.current_cell = None

        self.goal_node = None
        self.start_node = None

        # The current robot needs to go to the des pos algorithm, which is advanced based on this.
        self.des_node = None
        self.des_pos = None

        # The robot needs to go to a series of subsequent des node pos
        self.des_path_node = None
        self.des_path_pos = None

        self.V_all = None
        self.v_max = None

        # Upon reaching the destination, the robot no longer considers
        # its collision avoidance requirements and disappears by default.
        self.robot_exist = None

        self.L_predictive = 15
        self.K_horizon = 3

        self.reach_dis_inter = 2
        self.reach_dis_goal = 2
        self.robot_radius = 0.4

        self.pic_time_gap = 10
        self.resolution = 1

        self.queue_cost_coefficient = [1, 1, 1]
        self.run_cost_coefficient = 0.01

        # read map file
        start_list, goal_list, dimensions, obstacles = self.read_yaml_file()
        self.robots_num = len(start_list)
        self.pos_all = start_list
        self.goal_pos = goal_list

    def set_start_goal_node(self, start_idx, goal_idx):
        self.start_node = [start_idx] * self.robots_num
        self.goal_node = [goal_idx] * self.robots_num
        self.current_node = [start_idx] * self.robots_num
        self.previous_node = [start_idx] * self.robots_num

    def para_set_planner_Other_planner(self):
        des_pos = []
        for i in range(self.robots_num):
            pos = self.des_path_pos[i][0]
            des_pos.append(pos)
        self.des_pos = des_pos

    def para_set_planner(self):
        des_pos = []
        des_node = []
        for i in range(self.robots_num):
            pos = self.des_path_pos[i][0]
            des_pos.append(pos)
            node = self.des_path_node[i][0]
            des_node.append(node)
        self.des_pos = des_pos
        self.des_node = des_node

        for i in range(self.robots_num):
            self.des_path_pos[i][-1] = self.goal_pos[i]

    def del_des_path_first(self):
        for i in range(self.robots_num):
            if len(self.des_path_node[i]) > 1:
                del self.des_path_node[i][0]
                del self.des_path_pos[i][0]

    def update_state_idx(self, idx):
        if self.des_node is None:
            self.current_node[idx] = self.goal_node[idx]
        else:
            self.current_node[idx] = copy.copy(self.des_node[idx])
            self.previous_node[idx] = copy.copy(self.des_node[idx])
            if len(self.des_path_node[idx]) > 1:
                del self.des_path_node[idx][0]
                del self.des_path_pos[idx][0]
                self.des_pos[idx] = copy.copy(self.des_path_pos[idx][0])
                self.des_node[idx] = copy.copy(self.des_path_node[idx][0])

    def judge_reach_des(self, i, pos_i, simulator):
        if self.des_pos[i][0] == self.goal_pos[i][0] and self.des_pos[i][1] == self.goal_pos[i][1]:
            # des is goal
            if self.reach(pos_i, self.des_pos[i], self.reach_dis_goal):
                self.robot_exist[i] = False
                self.V_all[i] = [0, 0]
                simulator.agents_[i].agent_exist_ = False
                return True
            else:
                return False
        else:
            # des is not goal
            if self.reach(pos_i, self.des_pos[i], self.reach_dis_inter):
                return True
            else:
                return False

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
        if self.distance(p1, p2) < bound:
            return True
        else:
            return False

    def distance(self, pose1, pose2):
        return math.sqrt((pose1[0] - pose2[0]) ** 2 + (pose1[1] - pose2[1]) ** 2)

    def init_swarm(self):
        self.robot_exist = [True] * self.robots_num
        self.V_all = [[0, 0] for i in range(len(self.pos_all))]
        self.v_max = [5.0 for i in range(len(self.pos_all))]

    def read_yaml_file(self):
        yaml_file_name = self.pic_name
        start_list = []
        goal_list = []
        current_directory = os.getcwd()
        print(current_directory)
        with open(yaml_file_name, 'r') as file:
            try:
                data = yaml.safe_load(file)
                # print("YAML date:")
                # print(data)
                agents = data.get('agents', [])
                for agent in agents:
                    name = agent.get('name')
                    start = agent.get('start')
                    goal = agent.get('goal')
                    start_list.append(start)
                    goal_list.append(goal)
                    # print(f"Agent name: {name}")
                    # print(f"start pos: {start}")
                    # print(f"goal pos: {goal}")
                    # print()
                map_info = data.get('map', {})
                dimensions = map_info.get('dimensions')
                obstacles = map_info.get('obstacles', [])
                # print("map info:")
                # print(f"map size: {dimensions}")
                # print("obs position:")
                # for obstacle in obstacles:
                #     print(obstacle)
                return start_list, goal_list, dimensions, obstacles
            except yaml.YAMLError as e:
                print(f"read YAML file error: {e}")