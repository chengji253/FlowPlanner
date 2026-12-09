# FlowPlanner

Welcome to the FlowPlanner repository! 

Han Liu, Yu Jin, Mingyue Cui, Boyang Li, Tianjiang Hu; Kai Huang, "From Edge to Edge: A Flow-Inspired Scheduling Planner for Multi-Robot Systems”, *IEEE Transactions on Automation Science and Engineering  (T-ASE)*, 2026. 

[\[IEEE Xplore\]](https://ieeexplore.ieee.org/abstract/document/11355768) 
[\[arxiv\]](http://arxiv.org/abs/2409.06952)
[\[BiliBili\]](https://www.bilibili.com/video/BV1ZjkVBTE4Z/?spm_id_from=333.1007.top_right_bar_window_default_collection.content.click&vd_source=34f46d44c0db8637f43d73231a9826b9)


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

### Install

```bash
git clone https://github.com/chengji253/FlowPlanner.git
cd FlowPlanner
python -m pip install -r requirements.txt
```

The HiGHS backend was tested with Python 3.12 and SciPy 1.18.1.

### Run with HiGHS

Run the default map (`map-500-1.yaml`) with all 500 robots. FlowPlanner uses the open-source HiGHS solver through SciPy, so installing the dependencies is the only setup required. [HiGHS documentation](https://ergo-code.github.io/HiGHS/stable/)

```bash
python -m main_code.Simu_ORCA_flow --no-plots
```

For a quick check, use ten robots and a 40-step limit.

```bash
python -m main_code.Simu_ORCA_flow --robots 10 --max-steps 40 --no-plots
```

Pass a YAML path to choose a map. The following command enables plotting for map 3.

```bash
python -m main_code.Simu_ORCA_flow main_code/map_yaml/map-500-3.yaml
```

Each plotted run writes snapshots and three map figures (`cell_map.png`, `congestion_map.png`, and `network_adj.png`) to its own directory under `result/`. The script also supports direct execution with `python main_code/Simu_ORCA_flow.py`.

| Option | Behavior |
| --- | --- |
| `--solver {highs,gurobi}` | Use HiGHS by default or select Gurobi explicitly. |
| `--solver-time-limit SECONDS` | Set the time limit for each path selection solve. Defaults to 2 seconds. |
| `--robots N` | Run the first N agents from each map. Defaults to all agents. |
| `--max-steps N` | Set the step limit per map. Defaults to 2,000 steps of 0.1 seconds each. Runs stop early when all robots arrive. |
| `--no-plots` | Skip the map figures and trajectory snapshots. |

HiGHS models the squared congestion penalty exactly at integer robot counts. At the time limit it uses the best feasible assignment found so far. If it has no feasible assignment yet, FlowPlanner assigns paths in robot order using incremental path length and congestion costs. Candidate generation and model construction also contribute to scheduling time.

### Use Gurobi for comparison

Install the optional `gurobipy` package and select the original quadratic model with `--solver gurobi`. This one-robot example runs with the size-limited license bundled with `gurobipy`.

```bash
python -m pip install gurobipy
python -m main_code.Simu_ORCA_flow main_code/map_yaml/map-500-3.yaml --solver gurobi --robots 1 --no-plots
```

Use a full academic or commercial Gurobi license to run the 500-robot maps with this backend. Record the backend and solve time limit when comparing experiments, since tied optima and time-limited solutions can yield different paths. Fixes to nearest-neighbor selection and waypoint tracking can also affect results measured in earlier revisions. [Gurobi licensing guide](https://support.gurobi.com/hc/en-us/articles/360051597492-How-do-I-resolve-a-Model-too-large-for-size-limited-Gurobi-license-error)

### Run the tests

```bash
python -m unittest discover -s tests
```

### Source layout

- `main_code/Simu_ORCA_flow.py` connects the simulator and scheduler. Python scripts can use `FlowSimulation.initialize()` and `FlowSimulation.run()`.
- `main_code/para/swarm.py` tracks per-robot state, waypoints, and scenario parameters.
- `main_code/map_info/` reads scenarios, decomposes the map, and builds the planning graph.
- `main_code/flow_planner/` predicts congestion, selects paths, and assigns crossing positions.
- `main_code/ORCA/` contains local collision avoidance and simulation plotting.

## ⚓ ORCA Python Environment

We provide a clean ORCA Python environment that you can use as a foundation to build your own planner.

https://github.com/chengji253/RVO2-python

We would like to thank the authors of the [RVO2 Library](https://github.com/snape/RVO2). 



