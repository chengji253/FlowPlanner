from .Vector2 import Vector2


class Obstacle:
    """A vertex in a linked static obstacle ring."""

    def __init__(self):
        self.direction_ = Vector2()
        self.point_ = Vector2()
        self.next_ = None
        self.previous_ = None
        self.id_ = 0
        self.isConvex_ = False




