from collections import deque
from heapq import heappop, heappush
import math

INFINITY = float("inf")


class Dijkstra:
    def __init__(self):

        self.nodes = set()
        self.adjacency_list = {}
        self._node_order = {}

        self.start = None
        self.end = None

        self.path = None
        self.distance = None


    def init_node_edges(self, graph_edges):
        nodes = set()
        adjacency = {}
        for start, end, weight in graph_edges:
            if weight < 0 or math.isnan(weight):
                raise ValueError("Dijkstra edge weights must be nonnegative.")
            nodes.update((start, end))
            adjacency.setdefault(start, set()).add((end, weight))
            adjacency.setdefault(end, set())

        self.nodes = nodes
        self.adjacency_list = adjacency
        # Preserve the traversal order used to resolve equal distances in the original search.
        self._node_order = {node: order for order, node in enumerate(nodes.copy())}

    def shortest_path(self, start_node, end_node):
        """Return (path, distance), with an empty path if no route exists."""
        self.start = start_node
        self.end = end_node
        path = deque()
        self.path = path
        self.distance = INFINITY
        if start_node not in self.nodes or end_node not in self.nodes:
            return path, self.distance

        distances = {start_node: 0}
        previous_node = {}
        queue = [(0, self._node_order[start_node], start_node)]

        while queue:
            distance, _, node = heappop(queue)
            if distance != distances[node]:
                continue
            if node == end_node:
                self.distance = distance
                path.appendleft(node)
                while node != start_node:
                    node = previous_node[node]
                    path.appendleft(node)
                break

            for neighbor, weight in self.adjacency_list[node]:
                new_distance = distance + weight
                if new_distance < distances.get(neighbor, INFINITY):
                    distances[neighbor] = new_distance
                    previous_node[neighbor] = node
                    heappush(queue, (new_distance, self._node_order[neighbor], neighbor))

        return path, self.distance

    def print_result(self):
        """
        start/end = path to be calculated
        path = expected shorted path
        distance = expected distance of path
        """
        print('      start/end nodes: {0} -> {1}'.format(self.start, self.end))
        print('        shortest path: {0}'.format(self.path))
        print('       total distance: {0}'.format(self.distance))


