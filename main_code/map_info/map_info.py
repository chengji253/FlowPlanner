from itertools import groupby
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import networkx as nx
import numpy as np
from scipy.ndimage import binary_dilation

if __package__ == "map_info":
    from pathfinding.dijkstra import Dijkstra
else:
    from ..pathfinding.dijkstra import Dijkstra

from .bcd import bcd
from .scenario import ScenarioError, load_scenario


class MapInfo:
    """Class to manage map decomposition, pathfinding, and network construction for robotic swarm navigation."""

    def __init__(self, swarm, pic_name, resolution, *, scenario=None):
        """Initialize MapInfo with swarm, picture name, and resolution."""
        self.swarm = swarm
        self.pic_name = pic_name
        self.resolution = resolution
        self.scenario = scenario

        # Map dimensions and obstacles
        self.x_size = None
        self.y_size = None
        self.obstacles = None
        self.num_obs_rect = None
        self.obstacles_rect = None

        # Cell and node data
        self.number_cells = None
        self.cell_dict = {}  # Maps cell number to indices
        self.cell_info = {}  # Stores cell metadata (area, boundaries, etc.)
        self.delete_cell_list = None

        # Adj network
        self.node_all_adj = {}  # All nodes in the network
        self.edge_all_adj = {}  # All edges in the network

        self.node_to_goal = {}  # Paths from nodes to goal

        self.start_node = None
        self.end_node = None
        self.start_idx = None
        self.end_idx = None
        self.start_cell = None
        self.goal_cell = None

        self.path_all = None

        self.node_start_end = {}
        self.node_start_end_adj = {}

        self.node_to_neighborNode = {}

        # Map representations
        self.map_all = None  # Full map with cell IDs
        self.map_01 = None  # Obstacle mask (1 for obstacles, 0 for free space)
        self.dilated_map = None  # Dilated binary map for pathfinding

        # Algorithm instances
        self.dijkstra = Dijkstra()
        self.dijkstra_result = {}

        # Configuration parameters
        self.distance = 1
        self.num_grids = 3
        self.safety_dis = self.swarm.robot_radius * 2

        self.area_map = None
        self.area_dict = None
        self.area_capacity = None

    def init_main_yaml(self, plot_directory="."):
        """Initialize map decomposition and network construction from a YAML file."""
        logging.info("Map decomposition and network construction started!")
        self.read_map_yaml()

        self.extract_info()
        self.subdivide_cells(5, 5)
        self.construct_cell_structure()

        self.deal_with_resolution()

        self.node_all_adj.clear()
        self.edge_all_adj.clear()
        self.node_to_neighborNode.clear()
        self.dijkstra_result.clear()
        self.path_all = None
        self.adj_net_construct()

        self.edge_info_build()

        if plot_directory is not None:
            plot_directory = Path(plot_directory)
            self.draw_separate_cell(self.bcd_out_im, self.bcd_out_cells, plot_directory / "cell_map.png")
            self.draw_separate_cell_area(
                self.area_map, len(self.area_dict), plot_directory / "congestion_map.png"
            )
            self.draw_network_adj(plot_directory / "network_adj.png")

        self.construct_dijkstra()
        self.update_para()

    # --- Map Reading Methods ---
    def read_map_yaml(self):
        """Read and process a map from a YAML file."""
        _, _, dimensions, obstacles = self.input_map_yaml_file()
        binary_map = np.ones((dimensions[0] + 1, dimensions[1] + 1), dtype=int)

        self.x_size = dimensions[0]
        self.y_size = dimensions[1]
        # Set boundaries as obstacles
        binary_map[0, :] = 0
        binary_map[-1, :] = 0
        binary_map[:, 0] = 0
        binary_map[:, -1] = 0

        # Place obstacles
        for obs in obstacles:
            binary_map[obs[0], obs[1]] = 0

        # Perform Boustrophedon Cellular Decomposition
        bcd_out_im, bcd_out_cells, _, _, _ = bcd(binary_map)
        self._process_bcd_output(bcd_out_im, bcd_out_cells)

    def _process_bcd_output(self, bcd_out_im, bcd_out_cells):
        """Common processing for BCD output from image or YAML."""
        self.bcd_out_cells = bcd_out_cells
        self.bcd_out_im = bcd_out_im.copy()
        self.number_cells = bcd_out_cells
        self.map_all = bcd_out_im

        self.map_01 = (bcd_out_im == 0).astype(bcd_out_im.dtype)

        # Dilate map for safety
        structure_element = np.ones((3, 3))
        self.dilated_map = binary_dilation(self.map_01, structure=structure_element).astype(self.map_01.dtype)

        self.cell_dict = {label: [] for label in range(1, bcd_out_cells)}
        for x, y in np.argwhere(bcd_out_im > 0).tolist():
            self.cell_dict[bcd_out_im[x, y]].append([x, y])

    def edge_info_build(self):
        """Attach the sampled congestion areas to each directed edge."""
        for edge in self.edge_all_adj.values():
            start_node = edge['start']
            end_node = edge['end']
            start_nodes = self.node_start_end_adj if start_node == self.start_node else self.node_all_adj
            end_nodes = self.node_start_end_adj if end_node == self.end_node else self.node_all_adj
            edge['area_info'] = self.find_path_area_len(
                start_nodes[start_node]['pos'], end_nodes[end_node]['pos'], self.area_map
            )

    def find_path_area_len(self, start_pos, end_pos, map_n):
        """Return the lengths of consecutive runs of sampled areas on a segment."""
        start_row, start_col = start_pos
        end_row, end_col = end_pos
        rows, cols = map_n.shape

        if not (0 <= start_row < rows and 0 <= end_row < rows and
                0 <= start_col < cols and 0 <= end_col < cols):
            raise ValueError("Coordinates out of map bounds")

        delta_col = end_col - start_col
        delta_row = end_row - start_row
        if delta_col == 0 and delta_row == 0:
            col = min(round(start_col), cols - 1)
            row = min(round(start_row), rows - 1)
            return [(map_n[row, col], 0.0)]

        steps = int(max(abs(delta_col), abs(delta_row))) + 1
        col_step = delta_col / steps
        row_step = delta_row / steps
        samples = []
        for step in range(steps + 1):
            col = min(max(int(round(start_col + col_step * step)), 0), cols - 1)
            row = min(max(int(round(start_row + row_step * step)), 0), rows - 1)
            samples.append((col, row, map_n[row, col]))

        area_lengths = []
        # Measure each run independently using distances between its own samples.
        for area_id, run in groupby(samples, key=lambda sample: sample[2]):
            previous_col, previous_row, _ = next(run)
            length = 0
            for col, row, _ in run:
                length += np.sqrt((col - previous_col) ** 2 + (row - previous_row) ** 2)
                previous_col, previous_row = col, row
            if length > 0 and area_id != 0:
                area_lengths.append((area_id, round(length, 2)))

        return area_lengths

    def subdivide_cells(self, min_width=3, min_height=3):
        """Partition internal cells into labeled areas for congestion prediction."""
        areas = []
        last_cell = len(self.cell_dict) - 1
        for cell_id, coordinates in self.cell_dict.items():
            if cell_id == 0 or cell_id == last_cell:
                areas.append(coordinates.copy())
            elif coordinates:
                areas.extend(self._partition_cell(coordinates, min_width, min_height))

        self.area_dict = dict(enumerate(areas, start=1))
        self.area_map = np.zeros_like(self.map_all)
        for area_id, coordinates in self.area_dict.items():
            for x, y in coordinates:
                self.area_map[x, y] = area_id
        self.area_capacity = {area_id: len(coordinates) for area_id, coordinates in self.area_dict.items()}

    def _partition_cell(self, coordinates, min_width, min_height):
        """Yield nonempty tiles ordered by their x coordinate, then y."""
        points = np.array(coordinates)
        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)

        cell_width = max_x - min_x + 1
        cell_height = max_y - min_y + 1

        if cell_width < min_width and cell_height < min_height:
            yield coordinates.copy()
            return

        if cell_width < min_width and cell_height >= min_height * 3:
            horizontal_splits = 1
            vertical_splits = max(1, int(cell_height / min_height))
        elif cell_height < min_height and cell_width >= min_width * 3:
            horizontal_splits = max(1, int(cell_width / min_width))
            vertical_splits = 1
        else:
            horizontal_splits = max(1, int(cell_width / min_width))
            vertical_splits = max(1, int(cell_height / min_height))

        width = cell_width / horizontal_splits
        height = cell_height / vertical_splits
        cell_points = {tuple(point) for point in coordinates}

        for column in range(horizontal_splits):
            x_start = int(min_x + column * width)
            x_end = int(min_x + (column + 1) * width)
            for row in range(vertical_splits):
                y_start = int(min_y + row * height)
                y_end = int(min_y + (row + 1) * height)
                tile = [[x, y] for x in range(x_start, x_end) for y in range(y_start, y_end)
                        if (x, y) in cell_points]
                if tile:
                    yield tile

    def input_map_yaml_file(self):
        """Parse YAML file for map data."""
        scenario = self.scenario if self.scenario is not None else load_scenario(self.pic_name)
        agents = scenario.get('agents', [])
        start_list = [agent['start'] for agent in agents]
        goal_list = [agent['goal'] for agent in agents]
        grid = scenario['map']
        self.obs_inside_idx = grid.get('obs_inside', [])
        self.obs_vertices = grid['obs_vertices']
        return start_list, goal_list, grid['dimensions'], grid.get('obstacles', [])

    # --- Map Processing Methods ---
    def extract_info(self):
        """Extract map dimensions and cell information."""
        self.x_size = self.map_all.shape[0]
        self.y_size = self.map_all.shape[1]

        free_cells = [cell for label, cell in self.cell_dict.items() if label != 0 and cell]
        if not free_cells:
            raise ScenarioError(f"{self.pic_name}: map has no free cells.")
        self.cell_dict = dict(enumerate(free_cells))
        self.number_cells = len(self.cell_dict)

        self.cell_info.clear()
        # Extract cell boundaries and properties
        for map_value, cell in enumerate(free_cells, start=1):
            for x, y in cell:
                self.map_all[x, y] = map_value
            dic_n = {'area': len(cell)}
            y_up, y_down = self.find_up_down_boundary_cell(cell)
            left_up, left_down, right_up, right_down = self.find_left_right_boundary(y_up, y_down, cell)
            min_left_x, min_right_x, y_narrowest = self.find_inter_narrowest_edge(cell)

            dic_n.update({
                'idx': map_value,
                'left_up': [left_up, y_up],
                'left_down': [left_down, y_down],
                'right_up': [right_up, y_up],
                'right_down': [right_down, y_down],
                'pos': [(left_up + left_down + right_up + right_down) / 4 / self.resolution,
                        (y_up + y_down) / 2 / self.resolution]
            })

            narrowest_width = abs(min_right_x - min_left_x)
            up_width = abs(left_up - right_up)
            down_width = abs(left_down - right_down)
            dic_n['inter_exist'] = not (abs(narrowest_width - up_width) <= 2 or abs(narrowest_width - down_width) <= 2)
            if dic_n['inter_exist']:
                dic_n.update({'inter_left': [min_left_x, y_narrowest], 'inter_right': [min_right_x, y_narrowest]})

            self.cell_info[map_value] = dic_n

        self.start_cell = 1
        self.goal_cell = len(self.cell_info)


    def construct_cell_structure(self):
        """Build adjacency relationships between cells."""
        for i in range(1, self.number_cells + 1):
            cell_info_n = self.cell_info[i]
            left_down, right_down = cell_info_n['left_down'], cell_info_n['right_down']
            left_up, right_up = cell_info_n['left_up'], cell_info_n['right_up']

            # Find downward adjacent cells
            down_cell = set()
            for x in range(left_down[0], right_down[0] + 1):
                idx = [x, left_down[1] - 1]
                value = self.map_all[idx[0], idx[1]]
                if value != 0 and value != i:
                    down_cell.add(value)

            # Find upward adjacent cells
            up_cell = set()
            for x in range(left_up[0], right_up[0] + 1):
                idx = [x, right_up[1] + 1]
                value = self.map_all[idx[0], idx[1]]
                if value != 0 and value != i:
                    up_cell.add(value)

            self.cell_info[i].update({'down_cell': down_cell, 'up_cell': up_cell})

    def find_cell_map_value(self, cell_dict):
        value = None
        for idx in cell_dict:
            value = self.map_all[idx[0], idx[1]]
            break
        return value

    def find_up_down_boundary_cell(self, cell_dict):
        y_down = float('inf')
        y_up = -float('inf')
        for idx in cell_dict:
            if idx[1] <= y_down:
                y_down = idx[1]
            if idx[1] >= y_up:
                y_up = idx[1]
        return y_up, y_down

    def find_inter_narrowest_edge(self, cell_dict):
        row_bounds = {}
        for x, y in cell_dict:
            left_x, right_x = row_bounds.get(y, (x, x))
            row_bounds[y] = (min(left_x, x), max(right_x, x))

        min_width = float('inf')
        y_narrowest_list = []
        missing_row_bounds = (float('inf'), -float('inf'))

        for y in range(min(row_bounds), max(row_bounds) + 1):
            left_x, right_x = row_bounds.get(y, missing_row_bounds)
            width = right_x - left_x

            if width < min_width:
                min_width = width
                y_narrowest_list = [y]
            elif width == min_width:
                y_narrowest_list.append(y)

        y_narrowest = y_narrowest_list[len(y_narrowest_list) // 2]
        min_left_x, min_right_x = row_bounds.get(y_narrowest, missing_row_bounds)
        return min_left_x, min_right_x, y_narrowest

    def find_row_boundary(self, cell_dict, y):
        left_x = float('inf')
        right_x = -float('inf')
        for idx in cell_dict:
            if idx[1] == y:
                if idx[0] < left_x:
                    left_x = idx[0]
                if idx[0] > right_x:
                    right_x = idx[0]
        return left_x, right_x

    def find_left_right_boundary_cell(self, cell_dict):
        left_x = float('inf')
        right_x = -float('inf')

        for idx in cell_dict:

            if idx[0] < left_x:
                left_x = idx[0]

            if idx[0] > right_x:
                right_x = idx[0]
        return left_x, right_x

    def find_left_right_boundary(self, y_up, y_down, cell):
        left_up = float('inf')
        right_up = -float('inf')
        left_down = float('inf')
        right_down = -float('inf')

        if y_up == y_down:
            for idx in cell:
                if idx[1] == y_up:
                    if idx[0] < left_up:
                        left_up = idx[0]
                    if idx[0] > right_up:
                        right_up = idx[0]
            right_down = right_up
            left_down = left_up
        else:
            for idx in cell:
                if idx[1] == y_up:
                    if idx[0] < left_up:
                        left_up = idx[0]
                    if idx[0] > right_up:
                        right_up = idx[0]
                elif idx[1] == y_down:
                    if idx[0] > right_down:
                        right_down = idx[0]
                    if idx[0] < left_down:
                        left_down = idx[0]

        return left_up, left_down, right_up, right_down

    def find_up_down_boundary(self, x_left, x_right, cell):
        left_up = -float('inf')
        left_down = float('inf')
        right_up = -float('inf')
        right_down = float('inf')

        for idx in cell:
            if idx[0] == x_left:
                if idx[1] >= left_up:
                    left_up = idx[1]
                if idx[1] <= left_down:
                    left_down = idx[1]
            elif idx[0] == x_right:
                if idx[1] >= right_up:
                    right_up = idx[1]
                if idx[1] <= right_down:
                    right_down = idx[1]
            else:
                pass

        return left_up, left_down, right_up, right_down

    def deal_with_resolution(self):
        """Adjust cell coordinates based on resolution."""
        for cell in self.cell_info.values():
            for key in ['left_up', 'left_down', 'right_up', 'right_down']:
                cell[key] = [x / self.resolution for x in cell[key]]

    def delete_small_cell(self):
        """Mark cells with small y-gap for deletion."""
        self.delete_cell_list = {i for i in range(len(self.cell_info))
                                 if (self.cell_info[i]['left_up'][1] - self.cell_info[i]['left_down'][1]) <= 5}

    # --- Network Construction Methods ---
    def adj_net_construct(self):
        """Build the directed graph of transitions between cell boundaries."""
        self._add_boundary_nodes()

        intermediate_nodes = []
        for node_id, node in self.node_all_adj.items():
            if (len(node['cell_up_set']) == 1 and len(node['cell_down_set']) == 1 and
                    node['cell_up_set'] == node['cell_down_set']):
                intermediate_nodes.append([node_id, node['cell_up_set']])

        # Connect cell entries directly to exits or via interior nodes.
        for entry in range(len(self.node_all_adj)):
            for cell_id in self.node_all_adj[entry]['cell_up_set']:
                if self.cell_info[cell_id]['inter_exist']:
                    for interior in self.find_cell_inter_node(intermediate_nodes, cell_id):
                        if interior != entry:
                            self.add_new_edge(entry, interior, True)
                else:
                    for exit_node in range(len(self.node_all_adj)):
                        if cell_id in self.node_all_adj[exit_node]['cell_down_set']:
                            self.add_new_edge(entry, exit_node, True)

        # Add outgoing edges from interior nodes in a separate pass.
        for exit_node in range(len(self.node_all_adj)):
            for cell_id in self.node_all_adj[exit_node]['cell_down_set']:
                if self.cell_info[cell_id]['inter_exist']:
                    for interior in self.find_cell_inter_node(intermediate_nodes, cell_id):
                        if interior != exit_node:
                            self.add_new_edge(interior, exit_node, True)

        self._add_start_end_nodes_adj()

    def _add_boundary_nodes(self):
        """Place selectable waypoints on shared boundaries and interior cuts."""
        for cell_id in range(1, len(self.cell_info) + 1):
            cell = self.cell_info[cell_id]
            upper_neighbors = cell['up_cell']
            upper_edge = [cell['left_up'], cell['right_up']]
            if cell['inter_exist']:
                interior_edge = [cell['inter_left'], cell['inter_right']]
                self.add_new_node_one(cell, interior_edge, cell, interior_edge)

            for neighbor_id in upper_neighbors:
                neighbor = self.cell_info[neighbor_id]
                lower_edge = [neighbor['left_down'], neighbor['right_down']]
                self.add_new_node_one(cell, upper_edge, neighbor, lower_edge)

    def _add_start_end_nodes_adj(self, use_swarm_positions=False):
        """Add start and end nodes to the network."""
        s_cell_idx, g_cell_idx = 1, self.number_cells
        node_sum = len(self.node_all_adj)
        self.start_idx = self.start_node = node_sum
        self.end_idx = self.end_node = node_sum + 1
        self.node_start_end_adj = {}

        s_pos = self.swarm.start_ave_pos if use_swarm_positions else self.cell_info[s_cell_idx]['pos']
        g_pos = self.swarm.goal_ave_pos if use_swarm_positions else self.cell_info[g_cell_idx]['pos']
        self.node_start_end_adj[node_sum] = {'pos': s_pos, 'name': 'start', 'capacity': self.swarm.robots_num if not use_swarm_positions else 1}
        self.node_start_end_adj[node_sum + 1] = {'pos': g_pos, 'name': 'goal', 'capacity': self.swarm.robots_num if not use_swarm_positions else 1}

        for i in range(len(self.node_all_adj)):
            node_cell_set = self.node_all_adj[i].get('cell_set', set())
            ca = self.node_all_adj[i]['capacity']
            if s_cell_idx in node_cell_set:
                dis = self.list_distance(self.node_all_adj[i]['pos'], self.node_start_end_adj[node_sum]['pos'])
                self.edge_all_adj[f"{node_sum},{i}"] = \
                    {'capacity': ca, 'dis': dis, 'start': node_sum, 'end': i}
            if g_cell_idx in node_cell_set:
                dis = self.list_distance(self.node_all_adj[i]['pos'], self.node_start_end_adj[node_sum + 1]['pos'])
                self.edge_all_adj[f"{i},{node_sum + 1}"] = \
                    {'capacity': ca, 'dis': dis, 'start': i, 'end': node_sum + 1}

    def add_new_node_only_one(self, cell_n, cell_n_edge, cell_m, cell_m_edge):
        """Represent all candidate positions on a shared edge with one node."""
        node_option_pos = self._shared_edge_positions(cell_n_edge, cell_m_edge)
        if len(node_option_pos):
            self.create_new_node(cell_n, cell_m, node_option_pos)

    def add_new_node_one(self, cell_n, cell_n_edge, cell_m, cell_m_edge):
        """Group candidate positions on a shared edge into nodes of up to four."""
        positions = self._shared_edge_positions(cell_n_edge, cell_m_edge)
        positions_per_node = 4
        for first in range(0, len(positions), positions_per_node):
            self.create_new_node(cell_n, cell_m, positions[first:first + positions_per_node], True)

    def _shared_edge_positions(self, first_edge, second_edge):
        start, end = self.overlap_segment(first_edge[0], first_edge[1], second_edge[0], second_edge[1])
        if start is None:
            return []
        return self.calculate_discrete_positions(start, end, self.safety_dis)

    def create_new_node(self, cell_n, cell_m, node_option_pos, use_adj=False):
        """Create a new node with given position options."""
        node_pos = self.compute_ave_pos(node_option_pos)

        target_dict = self.node_all_adj

        idx = len(target_dict)
        cell_set = {cell_n['idx'], cell_m['idx']}
        cell_up_set = {cell_m['idx']}
        cell_down_set = {cell_n['idx']}
        target_dict[idx] = {
            'pos': node_pos, 'capacity': len(node_option_pos), 'cell_set': cell_set,
            'cell_up_set': cell_up_set, 'cell_down_set': cell_down_set,
            'node_idx': idx, 'node_option_pos': node_option_pos, 'node_option_num': len(node_option_pos)
        }

    def add_new_edge(self, i, j, use_adj=False):
        """Add an edge between two nodes with computed capacity."""
        source = self.node_all_adj[i]['pos']
        destination = self.node_all_adj[j]['pos']
        length = self.list_distance(source, destination)
        capacity = self.compute_edge_capacity(i, j, use_adj)
        self.edge_all_adj[f"{i},{j}"] = {'capacity': capacity, 'dis': length, 'start': i, 'end': j}
        self.node_to_neighborNode.setdefault(i, set()).add(j)

    def construct_dijkstra(self):
        """Construct Dijkstra's adjacency list from edges."""
        graph_edges = []
        for edge, info in self.edge_all_adj.items():
            node_start, node_end = map(int, edge.split(','))
            dis = round(info['dis'], 2)
            graph_edges.append([node_start, node_end, dis])
        self.dijkstra.init_node_edges(graph_edges)
        self.dijkstra_result.clear()

    # --- Pathfinding Methods ---
    def find_path_mid(self, start_node, end_node, mid_node):
        path_to_mid, distance_to_mid = self._get_dijkstra_path(start_node, mid_node)
        if not path_to_mid:
            return [], math.inf

        path_from_mid, distance_from_mid = self._get_dijkstra_path(mid_node, end_node)
        if not path_from_mid:
            return [], math.inf

        return path_to_mid[:-1] + path_from_mid, distance_to_mid + distance_from_mid

    def _get_dijkstra_path(self, start, end):
        """Helper to get cached or compute Dijkstra path."""
        name = (start, end)
        if name not in self.dijkstra_result:
            path, dis = self.dijkstra.shortest_path(start, end)
            self.dijkstra_result[name] = {'path': list(path), 'dis': dis}
        return self.dijkstra_result[name]['path'], self.dijkstra_result[name]['dis']

    # --- Utility Methods ---

    def list_distance(self, l1, l2):
        """Calculate Euclidean distance between two points."""
        return np.linalg.norm(np.array(l1) - np.array(l2))

    def calculate_discrete_positions(self, p1, p2, step):
        """Generate discrete points between two positions."""
        distance = self.list_distance(p1, p2)
        positions_count = int(distance // step)
        return [tuple(p1[i] + j * step / distance * (p2[i] - p1[i])
                      for i in range(2)) for j in range(1, positions_count)]

    def compute_edge_capacity(self, i, j, use_adj=False):
        """Compute edge capacity based on geometry."""

        node_all = self.node_all_adj
        pos_i, pos_j = node_all[i]['pos'], node_all[j]['pos']
        ca_min = min(node_all[i]['capacity'], node_all[j]['capacity'])
        dis = self.list_distance(pos_i, pos_j)
        angle = math.atan2(pos_j[1] - pos_i[1], pos_j[0] - pos_i[0])

        capacity_edge = max(int(math.sin(angle) * dis / (2 * self.safety_dis) * ca_min), 1)
        if math.isnan(capacity_edge):
            print("input NaN，check!。")
        return capacity_edge

    def overlap_segment(self, n_p1, n_p2, m_p1, m_p2):
        """Find overlapping segment between two horizontal lines."""
        x1, x2 = sorted([n_p1[0], n_p2[0]])
        x3, x4 = sorted([m_p1[0], m_p2[0]])
        start, end = max(x1, x3), min(x2, x4)
        return ([start, n_p1[1]], [end, n_p1[1]]) if start <= end else (None, None)

    def compute_ave_pos(self, positions):
        """Compute average position from a list of positions."""
        return tuple(np.mean([p[i] for p in positions]) for i in range(2))

    def find_cell_inter_node(self, inter_node_list, cell):
        """Find intermediate node for a given cell."""
        node_li = []
        for node_id, cell_set in inter_node_list:
            if cell in cell_set:
                node_li.append(node_id)
        return node_li

    def update_para(self):
        """Update swarm parameters."""
        self.swarm.current_node = np.ones((self.swarm.robots_num, 2), dtype=int) * self.start_node

    # --- Visualization Methods ---

    def draw_network_adj(self, filename="network_adj.png"):
        """Draw the network graph."""
        G = nx.Graph()
        for node, data in {**self.node_all_adj, **self.node_start_end_adj}.items():
            G.add_node(node, pos=data['pos'])
        for edge, info in self.edge_all_adj.items():
            node_start, node_end = map(int, edge.split(','))
            G.add_edge(node_start, node_end, capacity=info['capacity'])

        fig, ax = plt.subplots(figsize=(10, 8))
        for node_id in range(len(self.node_all_adj)):
            for pos in self.node_all_adj[node_id]['node_option_pos']:
                radius = self.swarm.robot_radius
                circle = Circle((pos[0], pos[1]), radius, fill=False, edgecolor='r', linewidth=2)
                ax.add_patch(circle)

        pos = nx.get_node_attributes(G, 'pos')
        nx.draw(G, pos, ax=ax, with_labels=True, node_color='skyblue', node_size=30, edge_color='k', width=0.2,
                style='dashed')
        ax.axis('equal')
        fig.savefig(filename, dpi=300)
        plt.close(fig)

    def draw_separate_cell(self, separate_map, cells_number, filename="cell_map.png"):
        """Save the labeled decomposition of free space into cells."""
        labels = ((cell['pos'], f"Ce{cell['idx']}") for cell in self.cell_info.values())
        self._draw_labeled_grid(separate_map, cells_number, labels, filename)

    def draw_separate_cell_area(self, separate_map, cells_number, filename="congestion_map.png"):
        """Save the labeled congestion areas."""
        labels = []
        for coordinates in self.area_dict.values():
            sum_x = 0
            sum_y = 0
            for point in coordinates:
                sum_x += point[0]
                sum_y += point[1]
            center = (sum_x / len(coordinates), sum_y / len(coordinates))
            first_point = coordinates[0]
            area_id = self.area_map[first_point[0], first_point[1]]
            labels.append((center, f"r{area_id}"))
        self._draw_labeled_grid(separate_map, cells_number, labels, filename)

    def _draw_labeled_grid(self, grid, label_count, labels, filename):
        fig, ax = plt.subplots(figsize=(10, 8))
        display_img = np.random.randint(0, 255, (*grid.shape, 3), dtype=np.uint8)
        for area_id in range(label_count + 1):
            display_img[grid == area_id] = np.random.randint(0, 255, 3)
        display_img[grid == 0] = [0, 0, 0]

        for pos, label in labels:
            ax.text(pos[0] * self.resolution, pos[1] * self.resolution, label, ha='center', va='center')
        for cell in self.cell_info.values():
            if cell['inter_exist']:
                ax.plot([cell['inter_left'][0], cell['inter_right'][0]],
                        [cell['inter_left'][1], cell['inter_right'][1]], 'r--')

        ax.imshow(np.flipud(np.rot90(display_img)))
        ax.invert_yaxis()
        fig.savefig(filename, dpi=300)
        plt.close(fig)

    def draw_mapInfo(self):
        self.draw_separate_cell(self.area_map, len(self.area_dict))
        self.draw_separate_cell_area(self.area_map, len(self.area_dict))
        self.draw_network_adj()

    def path_set_search(self):
        """Populate the full set of candidate paths."""
        self._search_path_set(prune=False)

    def path_set_search_pruned(self):
        """Return candidate paths pruned by the nearest entry and exit nodes."""
        return self._search_path_set(prune=True)

    def path_set_search_purning(self):
        """Compatibility name for the pruned path search."""
        return self.path_set_search_pruned()

    def _search_path_set(self, prune):
        path_all = {}
        start_nodes_by_cell = {}
        goal_nodes_by_cell = {}
        for robot_idx in range(self.swarm.robots_num):
            if not self.swarm.robot_exist[robot_idx]:
                continue

            current_cell = self.swarm.current_cell[robot_idx]
            goal_cell = self.swarm.goal_cell[robot_idx]
            goal_node = self.swarm.goal_node[robot_idx]
            if current_cell == goal_cell:
                path_all[len(path_all)] = {
                    'path_node': [goal_node], 'path_length': 1,
                    'start_node': goal_node, 'end_node': goal_node, 'robot_idx': robot_idx,
                }
                continue

            if current_cell not in start_nodes_by_cell:
                start_nodes_by_cell[current_cell] = self.find_cell_up_node(current_cell)
            start_nodes = start_nodes_by_cell[current_cell]
            if not start_nodes:
                previous_paths = self.swarm.des_path_node
                if previous_paths is not None and len(previous_paths[robot_idx]) >= 2:
                    path_all[len(path_all)] = {
                        'path_node': previous_paths[robot_idx].copy(), 'path_length': 1,
                        'start_node': self.swarm.previous_node[robot_idx],
                        'end_node': goal_node, 'robot_idx': robot_idx,
                    }
                continue

            if goal_cell not in goal_nodes_by_cell:
                goal_nodes_by_cell[goal_cell] = self.find_cell_down_node(goal_cell)
            goal_nodes = goal_nodes_by_cell[goal_cell]
            node_pairs = [(start_nodes, goal_nodes)]
            if prune:
                nearest_start, remaining_start = self.find_potential_node(start_nodes, robot_idx, use_pos_n=True)
                nearest_goal, _ = self.find_potential_node(goal_nodes, robot_idx, use_pos_n=False)
                node_pairs = [(nearest_start, goal_nodes), (remaining_start, nearest_goal)]

            for starts, destinations in node_pairs:
                for start_node in starts:
                    for mid_node in destinations:
                        path_node, path_length = self.find_path_mid(start_node, goal_node, mid_node)
                        if len(path_node) < 2:
                            continue
                        path_length = self.revise_path_length_cell(robot_idx, goal_node, path_node, path_length)
                        if math.isfinite(path_length):
                            path_all[len(path_all)] = {
                                'path_node': path_node, 'path_length': path_length,
                                'start_node': start_node, 'end_node': goal_node, 'robot_idx': robot_idx,
                            }

        self.path_all = path_all
        return path_all

    def find_potential_node(self, node_list, robot_idx, use_pos_n):
        if use_pos_n is True:
            pos_n = self.swarm.pos_all[robot_idx]
        else:
            pos_n = self.swarm.goal_pos[robot_idx]

        distance_dict = {}
        for node_n in node_list:
            node_pos = self.node_all_adj[node_n]['pos']
            dis = self.list_distance(node_pos, pos_n)
            distance_dict[node_n] = dis
        sorted_nodes = sorted(distance_dict.items(), key=lambda item: item[1])
        nearest_num = 5
        nearest_nodes = [node for node, _ in sorted_nodes[:nearest_num]]
        remaining_nodes = [node for node, _ in sorted_nodes[nearest_num:]]
        return nearest_nodes, remaining_nodes

    def find_cell_down_node(self, cell_idx):
        return [node_id for node_id, node in self.node_all_adj.items() if cell_idx in node['cell_up_set']]

    def find_cell_up_node(self, cell_idx):
        return [node_id for node_id, node in self.node_all_adj.items() if cell_idx in node['cell_down_set']]

    def revise_path_length_cell(self, i, g_i, path_node, path_length):
        if len(path_node) >= 2:

            first_node = path_node[0]

            second_to_last_node = path_node[-2]

            dis2 = self.node_dis_dij(second_to_last_node, g_i)

            current_pos = self.swarm.pos_all[i]
            goal_pos = self.swarm.goal_pos[i]

            first_pos = self.node_all_adj[first_node]['pos']

            second_last_pos = self.node_all_adj[second_to_last_node]['pos']

            dis1_n = self.swarm.distance(current_pos, first_pos)
            dis2_n = self.swarm.distance(goal_pos, second_last_pos)

            path_length = path_length - dis2 + dis1_n + dis2_n
            return path_length
        else:
            return path_length

    def find_path_length(self, path_node_list):
        path_len = 0
        capacity_sum = 0
        for i in range(len(path_node_list) - 1):
            node1 = path_node_list[i]
            node2 = path_node_list[i+1]
            edge = str(node1) + "," + str(node2)
            if edge in self.edge_all_adj:
                length = self.edge_all_adj[edge]['dis']
                capa = self.edge_all_adj[edge]['capacity']
                capacity_sum += capa
                path_len += length
        capacity_ave = capacity_sum/(len(path_node_list) + 1)
        return path_len, capacity_ave

    def node_dis_dij(self, node1, node2):
        node_set = self.dijkstra.adjacency_list[node1]
        for n in node_set:
            if n[0] == node2:
                dis = n[1]
                return dis
