from .Obstacle import Obstacle
from .Vector2 import RVO_EPSILON, absSq, det, leftOf

RVO_MAX_LEAF_SIZE = 10


class AgentTreeNode:
    """A bounding box and the agent slice it covers."""

    def __init__(self):
        self.begin = 0
        self.end = 0
        self.left = 0
        self.right = 0
        self.maxX = 0.0
        self.maxY = 0.0
        self.minX = 0.0
        self.minY = 0.0

    def distance_sq(self, position):
        """Return the squared distance from a position to the bounding box."""
        below_x = max(0.0, self.minX - position.x_)
        above_x = max(0.0, position.x_ - self.maxX)
        below_y = max(0.0, self.minY - position.y_)
        above_y = max(0.0, position.y_ - self.maxY)
        return below_x * below_x + above_x * above_x + below_y * below_y + above_y * above_y


class ObstacleTreeNode:
    def __init__(self):
        self.obstacle = None
        self.left = None
        self.right = None


class KdTree:

    def __init__(self, simulator):
        self.agents_ = []
        self.agentTree_ = []
        self.obstacleTree_ = None
        self.simulator_ = simulator

    def __del__(self):
        self.deleteObstacleTree(self.obstacleTree_)

    def buildAgentTree(self):
        self.agents_ = [agent for agent in self.simulator_.agents_ if agent.agent_exist_]
        num_agents = len(self.agents_)
        max_nodes = max(0, 2 * num_agents - 1)
        if max_nodes > len(self.agentTree_):
            self.agentTree_.extend(AgentTreeNode() for _ in range(max_nodes - len(self.agentTree_)))
        if num_agents:
            self.buildAgentTreeRecursive(0, num_agents, 0)

    def buildAgentTreeRecursive(self, begin, end, node):
        bounds = self.agentTree_[node]
        agents = self.agents_
        bounds.begin = begin
        bounds.end = end
        position = agents[begin].position_
        bounds.minX = bounds.maxX = position.x_
        bounds.minY = bounds.maxY = position.y_

        for i in range(begin + 1, end):
            position = agents[i].position_
            bounds.maxX = max(bounds.maxX, position.x_)
            bounds.minX = min(bounds.minX, position.x_)
            bounds.maxY = max(bounds.maxY, position.y_)
            bounds.minY = min(bounds.minY, position.y_)

        if end - begin <= RVO_MAX_LEAF_SIZE:
            return

        # Partition in place along the longest side of the bounding box.
        if bounds.maxX - bounds.minX > bounds.maxY - bounds.minY:
            axis = "x_"
            split = 0.5 * (bounds.maxX + bounds.minX)
        else:
            axis = "y_"
            split = 0.5 * (bounds.maxY + bounds.minY)

        left, right = begin, end
        while left < right:
            while left < right and getattr(agents[left].position_, axis) < split:
                left += 1
            while right > left and getattr(agents[right - 1].position_, axis) >= split:
                right -= 1
            if left < right:
                agents[left], agents[right - 1] = agents[right - 1], agents[left]
                left += 1
                right -= 1
        if left == begin or left == end:
            # Fall back to two nonempty slices when the spatial split is one-sided.
            left = (begin + end) // 2

        bounds.left = node + 1
        bounds.right = node + 2 * (left - begin)
        self.buildAgentTreeRecursive(begin, left, bounds.left)
        self.buildAgentTreeRecursive(left, end, bounds.right)

    def buildObstacleTree(self):
        self.deleteObstacleTree(self.obstacleTree_)
        obstacles = self.simulator_.obstacles_
        self.obstacleTree_ = self.buildObstacleTreeRecursive(obstacles)

    def buildObstacleTreeRecursive(self, obstacles):
        if obstacles:
            node = ObstacleTreeNode()
            optimalSplit = 0
            minLeft = len(obstacles)
            minRight = len(obstacles)
            for i in range(len(obstacles)):
                leftSize = 0
                rightSize = 0
                obstacleI1 = obstacles[i]
                obstacleI2 = obstacleI1.next_
                for j in range(len(obstacles)):
                    if i != j:
                        obstacleJ1 = obstacles[j]
                        obstacleJ2 = obstacleJ1.next_
                        j1LeftOfI = leftOf(obstacleI1.point_, obstacleI2.point_, obstacleJ1.point_)
                        j2LeftOfI = leftOf(obstacleI1.point_, obstacleI2.point_, obstacleJ2.point_)
                        if j1LeftOfI >= -RVO_EPSILON and j2LeftOfI >= -RVO_EPSILON:
                            leftSize += 1
                        elif j1LeftOfI <= RVO_EPSILON and j2LeftOfI <= RVO_EPSILON:
                            rightSize += 1
                        else:
                            leftSize += 1
                            rightSize += 1
                        if (max(leftSize, rightSize), min(leftSize, rightSize)) >= (max(minLeft, minRight), min(minLeft, minRight)):
                            break
                if (max(leftSize, rightSize), min(leftSize, rightSize)) < (max(minLeft, minRight), min(minLeft, minRight)):
                    minLeft = leftSize
                    minRight = rightSize
                    optimalSplit = i
            leftObstacles = [None] * minLeft
            rightObstacles = [None] * minRight
            leftCounter = 0
            rightCounter = 0
            i = optimalSplit
            obstacleI1 = obstacles[i]
            obstacleI2 = obstacleI1.next_
            for j in range(len(obstacles)):
                if i != j:
                    obstacleJ1 = obstacles[j]
                    obstacleJ2 = obstacleJ1.next_
                    j1LeftOfI = leftOf(obstacleI1.point_, obstacleI2.point_, obstacleJ1.point_)
                    j2LeftOfI = leftOf(obstacleI1.point_, obstacleI2.point_, obstacleJ2.point_)
                    if j1LeftOfI >= -RVO_EPSILON and j2LeftOfI >= -RVO_EPSILON:
                        leftObstacles[leftCounter] = obstacles[j]
                        leftCounter += 1
                    elif j1LeftOfI <= RVO_EPSILON and j2LeftOfI <= RVO_EPSILON:
                        rightObstacles[rightCounter] = obstacles[j]
                        rightCounter += 1
                    else:
                        t = det(obstacleI2.point_ - obstacleI1.point_, obstacleJ1.point_ - obstacleI1.point_) / det(obstacleI2.point_ - obstacleI1.point_, obstacleJ1.point_ - obstacleJ2.point_)
                        splitPoint = obstacleJ1.point_ + t * (obstacleJ2.point_ - obstacleJ1.point_)
                        newObstacle = Obstacle()
                        newObstacle.direction_ = obstacleJ1.direction_
                        newObstacle.point_ = splitPoint
                        newObstacle.next_ = obstacleJ2
                        newObstacle.previous_ = obstacleJ1
                        newObstacle.id_ = len(self.simulator_.obstacles_)
                        newObstacle.isConvex_ = True
                        self.simulator_.obstacles_.append(newObstacle)
                        obstacleJ1.next_ = newObstacle
                        obstacleJ2.previous_ = newObstacle
                        if j1LeftOfI > 0.0:
                            leftObstacles[leftCounter] = obstacleJ1
                            leftCounter += 1
                            rightObstacles[rightCounter] = newObstacle
                            rightCounter += 1
                        else:
                            rightObstacles[rightCounter] = obstacleJ1
                            rightCounter += 1
                            leftObstacles[leftCounter] = newObstacle
                            leftCounter += 1
            node.obstacle = obstacleI1
            node.left = self.buildObstacleTreeRecursive(leftObstacles)
            node.right = self.buildObstacleTreeRecursive(rightObstacles)
            return node
        return None

    def computeAgentNeighbors(self, agent, rangeSq):
        if self.agents_:
            self.queryAgentTreeRecursive(agent, rangeSq, 0)

    def computeObstacleNeighbors(self, agent, rangeSq):
        self.queryObstacleTreeRecursive(agent, rangeSq, self.obstacleTree_)

    def deleteObstacleTree(self, node):
        if node:
            self.deleteObstacleTree(node.left)
            self.deleteObstacleTree(node.right)
            del node

    def queryAgentTreeRecursive(self, agent, rangeSq, node):
        bounds = self.agentTree_[node]
        if bounds.end - bounds.begin <= RVO_MAX_LEAF_SIZE:
            for i in range(bounds.begin, bounds.end):
                rangeSq = agent.insertAgentNeighbor(self.agents_[i], rangeSq)
            return rangeSq

        left_distance = self.agentTree_[bounds.left].distance_sq(agent.position_)
        right_distance = self.agentTree_[bounds.right].distance_sq(agent.position_)
        # Query the nearer child first, breaking ties in favor of the right child.
        if left_distance < right_distance:
            near_node, near_distance = bounds.left, left_distance
            far_node, far_distance = bounds.right, right_distance
        else:
            near_node, near_distance = bounds.right, right_distance
            far_node, far_distance = bounds.left, left_distance
        if near_distance < rangeSq:
            rangeSq = self.queryAgentTreeRecursive(agent, rangeSq, near_node)
            if far_distance < rangeSq:
                rangeSq = self.queryAgentTreeRecursive(agent, rangeSq, far_node)
        return rangeSq

    def queryObstacleTreeRecursive(self, agent, rangeSq, node):
        if node:
            obstacle1 = node.obstacle
            obstacle2 = obstacle1.next_
            agentLeftOfLine = leftOf(obstacle1.point_, obstacle2.point_, agent.position_)
            self.queryObstacleTreeRecursive(agent, rangeSq, node.left if agentLeftOfLine >= 0.0 else node.right)
            distSqLine = agentLeftOfLine * agentLeftOfLine / absSq(obstacle2.point_ - obstacle1.point_)
            if distSqLine < rangeSq:
                if agentLeftOfLine < 0.0:
                    agent.insertObstacleNeighbor(node.obstacle, rangeSq)
                self.queryObstacleTreeRecursive(agent, rangeSq, node.right if agentLeftOfLine >= 0.0 else node.left)

    def queryVisibility(self, vector1, vector2, radius):
        return self.queryVisibilityRecursive(vector1, vector2, radius, self.obstacleTree_)

    def queryVisibilityRecursive(self, vector1, vector2, radius, node):
        if node:
            obstacle1 = node.obstacle
            obstacle2 = obstacle1.next_
            q1LeftOfI = leftOf(obstacle1.point_, obstacle2.point_, vector1)
            q2LeftOfI = leftOf(obstacle1.point_, obstacle2.point_, vector2)
            invLengthI = 1.0 / absSq(obstacle2.point_ - obstacle1.point_)
            if q1LeftOfI >= 0.0 and q2LeftOfI >= 0.0:
                return self.queryVisibilityRecursive(vector1, vector2, radius, node.left) and ((q1LeftOfI * q1LeftOfI * invLengthI >= radius * radius and q2LeftOfI * q2LeftOfI * invLengthI >= radius * radius) or self.queryVisibilityRecursive(vector1, vector2, radius, node.right))
            if q1LeftOfI <= 0.0 and q2LeftOfI <= 0.0:
                return self.queryVisibilityRecursive(vector1, vector2, radius, node.right) and ((q1LeftOfI * q1LeftOfI * invLengthI >= radius * radius and q2LeftOfI * q2LeftOfI * invLengthI >= radius * radius) or self.queryVisibilityRecursive(vector1, vector2, radius, node.left))
            if q1LeftOfI >= 0.0 and q2LeftOfI <= 0.0:
                return self.queryVisibilityRecursive(vector1, vector2, radius, node.left) and self.queryVisibilityRecursive(vector1, vector2, radius, node.right)
            point1LeftOfQ = leftOf(vector1, vector2, obstacle1.point_)
            point2LeftOfQ = leftOf(vector1, vector2, obstacle2.point_)
            invLengthQ = 1.0 / absSq(vector2 - vector1)
            return point1LeftOfQ * point2LeftOfQ >= 0.0 and point1LeftOfQ * point1LeftOfQ * invLengthQ > radius * radius and point2LeftOfQ * point2LeftOfQ * invLengthQ > radius * radius and self.queryVisibilityRecursive(vector1, vector2, radius, node.left) and self.queryVisibilityRecursive(vector1, vector2, radius, node.right)
        return True
