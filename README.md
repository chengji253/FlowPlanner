# FlowPlanner
[T-ASE 2026] From Edge to Edge: A Flow-Inspired Scheduling Planner for Multi-Robot Systems


paper: http://arxiv.org/abs/2409.06952

## 📜 Introduction

Trajectory planning is crucial in multi-robot systems, particularly in environments with numerous obstacles. While extensive research has been conducted in this field, the challenge of coordinating multiple robots to flow collectively from one side of the map to the other—such as in crossing missions through obstacle-rich spaces—has received limited attention.
This paper focuses on this directional traversal scenario by introducing a  real-time scheduling scheme that enables multi-robot systems to move from edge to edge, emulating the smooth and efficient flow of water. Inspired by network flow optimization, our scheme decomposes the environment into a flow-based network structure, enabling the efficient allocation of robots to paths based on real-time congestion levels. The proposed scheduling planner operates on top of existing collision avoidance algorithms, aiming to minimize overall traversal time by balancing detours and waiting times.
Simulation results demonstrate the effectiveness of the proposed scheme in achieving fast and coordinated traversal. Furthermore, real-world flight tests with ten drones validate its practical feasibility. This work contributes a flow-inspired, real-time scheduling planner tailored for directional multi-robot traversal in complex, obstacle-rich environments.

### System overview

<div align=center><img src="imgs/system.png" height=100% width=100% ></div>

## 📍Demos

https://github.com/user-attachments/assets/2af631ec-f7e4-4688-a8ff-6cd915e7d03a

https://github.com/user-attachments/assets/b6301fc8-3cc4-4db8-b71a-2c419a0a6b28




## 🛠️ Quick start


Requirements
- Gurobi
[Install Gurobi Optimizer](https://support.gurobi.com/hc/en-us/articles/4534161999889-How-do-I-install-Gurobi-Optimizer)

- json, logging, colorlog, itertools, matplotlib, numpy, networkx

Run the script directly.
```bash
git clone https://github.com/chengji253/FlowPlanner
cd FlowPlanner/main_code
python3 Simu_ORCA_flow.py
```
