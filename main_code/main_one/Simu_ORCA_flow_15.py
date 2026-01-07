import random
import time
from ORCA.Vector2 import *
from ORCA.ORCA_Simulator import *
from ORCA.plotPic import *
import os
import json
from map_info import map_info
from flow_planner import flow_main
from para import swarm


# 控制是否输出时间和位置
RVO_OUTPUT_TIME_AND_POSITIONS = 1
# 定义常量
RVO_TWO_PI = 2 * math.pi


class Simu_ORCA_flow:

    def __init__(self, str_now):
        # self.pic_name = "pic/map_yaml/m1-10-corridor.yaml"
        # self.pic_name = "pic/map_yaml/m1-500-maze-3.yaml"
        self.pic_name = "pic/map_yaml/m1-500-forest-2.yaml"
        # self.pic_name = "pic/cmpp/m1-cmpp-forest.yaml"

        self.file_main = "result/test_flow_" + str_now

        self.simulator = ORCA_Simulator()

        self.boundary = None
        self.name = None
        self.path_all = []

        self.reach_dis_goal = None
        self.reach_dis_inter = None

        self.area_flow_planner = None

        self.mapInfo = None

        self.swarm = swarm.Swarm(self.pic_name)
        self.swarm.robot_radius = 0.4

        self.resolution = 1

        self.pic_time_gap = 10


    def setup_scenario(self):
        # 设定全局时间步长
        self.simulator.setTimeStep(0.1)

        self.boundary = [[0, self.mapInfo.x_size], [0, self.mapInfo.y_size]]

        self.reach_dis_goal = 0.5
        self.reach_dis_inter = 1

        self.name = self.file_main + "/snap" + str(self.simulator.getGlobalTime()) + ".png"

        # Set default parameters for subsequently added proxies
        # neighborDist, maxNeighbors, timeHorizon, timeHorizonObst, radius, maxSpeed,
        # self.simulator.setAgentDefaults(30.0, 20, 20.0, 20.0, 1.5, 5.0)
        self.simulator.setAgentDefaults(3.0, 20, 5.0, 5.0, self.swarm.robot_radius, 5.0)
        # self.simulator.setAgentDefaults(30.0, 20, 20.0, 20.0, 0.4, 5.0)


    def init_simulation_area_planner(self, L_predictive, K_horizon):
        self.swarm.init_swarm()
        self.swarm.compute_ave_start_goal_pos()
        self.mapInfo = map_info.MapInfo(self.swarm, self.pic_name, self.resolution)
        self.mapInfo.init_main_yaml()

        self.setup_scenario()
        self.set_agents()
        self.set_obstacles()
        self.simulator.init_simulator()

        self.init_state()
        self.update_state()

        self.area_flow_planner = flow_area.Flow_area_planner(self.swarm, self.mapInfo, L_predictive, K_horizon)

        self.swarm.set_start_goal_node(self.mapInfo.start_idx, self.mapInfo.end_idx, 0, self.mapInfo.number_cells - 1)
        self.flow_area_planner_run()

    def flow_area_planner_run(self):
        self.area_flow_planner.global_scheduler_run()
        des_path_node = self.area_flow_planner.des_path_node

        if len(des_path_node) != 0:
            if self.swarm.des_path_node is None:
                self.swarm.des_path_node = des_path_node
            else:
                for i in range(self.swarm.robots_num):
                    des_n = des_path_node[i]
                    if len(des_n) != 0:
                        self.swarm.des_path_node[i] = des_path_node[i]

            self.set_center_pos()
            self.area_flow_planner.local_scheduler_run()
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
                    pos = self.mapInfo.node_all_adj[node]['pos']
                    pos = [pos[0], pos[1]]
                pos_list.append(pos)
            des_path_pos.append(pos_list)
        self.swarm.des_path_pos = des_path_pos

    def set_agents(self):
        goals = []
        for i in range(len(self.swarm.pos_all)):
            pos_n = self.swarm.pos_all[i]
            goal = self.swarm.goal_pos[i]
            agent = Vector2(pos_n[0], pos_n[1])
            goal = Vector2(goal[0], goal[1])
            goals.append(goal)
            self.simulator.addAgent(agent)
        self.simulator.goals_info = goals

    def set_obstacles(self):
        for obs_v in self.mapInfo.obs_vertices:
            new_obstacle = []
            for obs in obs_v:
                x = obs[0]
                y = obs[1]
                new_obstacle.append(Vector2(x, y))
            self.simulator.obs_info.append(new_obstacle)
            self.simulator.addObstacle(new_obstacle)
        self.simulator.obs_info_deal()
        self.simulator.processObstacles()

    def update_visualization(self, t):
        # Output the current global time
        # print("time=" + str(simulator.getGlobalTime()))
        time = self.simulator.getGlobalTime()
        self.name = self.file_main + "/snap" + str(t) + ".png"
        visualize_traj_dynamic(self.simulator.agents_, self.simulator.obs_info, self.simulator.goals_info,
                               self.boundary, self.name, self.swarm, time)

    def set_preferred_velocities(self):
        for i in range(self.simulator.getNumAgents()):
            if self.simulator.agents_[i].agent_exist_ is False:
                continue
            position = self.simulator.getAgentPosition(i)
            goal_n = self.swarm.des_path_pos[i][0]
            goal_now = Vector2(goal_n[0], goal_n[1])
            # print("goal now=" + str(goal_now))
            if abs(goal_now - position) <= self.reach_dis_inter:
                self.swarm.update_state_idx(i)
            goal_vector = goal_now - self.simulator.getAgentPosition(i)
            if absSq(goal_vector) > 1.0:
                goal_vector = normalize(goal_vector)
            self.simulator.setAgentPrefVelocity(i, goal_vector)

    def reached_goal(self):
        goals = self.simulator.goals_info
        for i in range(self.simulator.getNumAgents()):
            if abs(self.simulator.getAgentPosition(i) - goals[i]) < self.reach_dis_goal:
                self.simulator.agents_[i].agent_exist_ = False

        for i in range(self.simulator.getNumAgents()):
            if self.simulator.agents_[i].agent_exist_ is True:
                # print("agent i=" + str(i) + "is exist")
                return False
        return True

    def update_state(self):
        for i in range(self.simulator.getNumAgents()):
            if self.simulator.agents_[i].agent_exist_ is False:
                continue
            pos_n = [self.simulator.agents_[i].position_.x_, self.simulator.agents_[i].position_.y_]
            self.swarm.pos_all[i] = pos_n
            pos_idx = [int(pos_n[0] * self.resolution), int(pos_n[1] * self.resolution)]

            size_n = self.mapInfo.map_01.shape
            if 0 <= pos_idx[0] < size_n[0] and 0 <= pos_idx[1] < size_n[1]:
                cell_idx = self.mapInfo.map_all[pos_idx[0], pos_idx[1]]
                if cell_idx != -1:
                    self.swarm.current_cell[i] = copy.copy(cell_idx)
                    # print("agent i="+ str(i) +" current cell=" + str(self.swarm.current_cell[i]))
            else:
                return

    def init_state(self):
        if self.swarm.previous_node is None:
            self.swarm.previous_node = [0] * self.swarm.robots_num
        if self.swarm.start_node is None:
            for idx, node in self.mapInfo.node_start_end_adj.items():
                if node['name'] == 'start':
                    self.swarm.start_node = [idx] * self.swarm.robots_num
        if self.swarm.current_cell is None:
            self.swarm.current_cell = [1] * self.swarm.robots_num
        if self.swarm.goal_cell is None:
            self.swarm.goal_cell = [len(self.mapInfo.cell_info)] * self.swarm.robots_num
        if self.swarm.goal_node is None:
            for idx, node in self.mapInfo.node_start_end_adj.items():
                if node['name'] == 'goal':
                    self.swarm.goal_node = [idx] * self.swarm.robots_num

    def mkdir_file(self):
        name_n = self.name
        folder_path = os.path.dirname(name_n)
        if os.path.exists(folder_path):
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
        else:  # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)

    def main(self):
        self.mkdir_file()
        # 执行并操作模拟
        t = 0
        while not self.reached_goal():
            if t >= 2000:
                break
            t += 1

            if t % self.pic_time_gap == 0:
                print("t=" + str(t))
                self.update_visualization(t)

            if t % 20 == 0:
                self.flow_area_planner_run()

            self.update_state()
            self.set_preferred_velocities()
            self.simulator.doStep()

            for i in range(self.swarm.robots_num):
                pos_i_vector = self.simulator.agents_[i].position_
                pos_i = [pos_i_vector.x_, pos_i_vector.y_]
                if self.swarm.judge_reach_des(i, pos_i, self.simulator):
                    self.swarm.update_state_idx(i)
        t += 1
        self.update_visualization(t)


if __name__ == "__main__":
    L_predictive = 15
    K_horizon = 3
    name = "f-L=" + str(L_predictive) + "-K=" + str(K_horizon)
    s1 = Simu_ORCA_flow(name)
    s1.init_simulation_area_planner(L_predictive, K_horizon)
    s1.main()