"""Count tracked vehicles as they cross a finite, directed line."""
from dataclasses import dataclass, field
from math import hypot

Point = tuple[float, float]


@dataclass
class LineCounter:
    start: Point
    end: Point
    margin: float = 4
    _anchors: dict[int, tuple[float, Point]] = field(default_factory=dict, init=False)
    _counted: set[int] = field(default_factory=set, init=False)

    def __post_init__(self):
        self.dx = self.end[0] - self.start[0]
        self.dy = self.end[1] - self.start[1]
        self.length = hypot(self.dx, self.dy)
        if not self.length:
            raise ValueError("Line endpoints must be distinct")

    def update(self, track_id: int, point: Point) -> str | None:
        if track_id in self._counted:
            return None
        x = point[0] - self.start[0]
        y = point[1] - self.start[1]
        distance = (self.dx * y - self.dy * x) / self.length
        if abs(distance) <= self.margin:
            return None
        previous = self._anchors.get(track_id)
        self._anchors[track_id] = (distance, point)
        if previous is None or (previous[0] > 0) == (distance > 0):
            return None
        old_distance, old_point = previous
        fraction = old_distance / (old_distance - distance)
        cross_x = old_point[0] - self.start[0] + fraction * (point[0] - old_point[0])
        cross_y = old_point[1] - self.start[1] + fraction * (point[1] - old_point[1])
        position = (cross_x * self.dx + cross_y * self.dy) / self.length**2
        if not 0 <= position <= 1:
            return None
        self._counted.add(track_id)
        del self._anchors[track_id]
        return "A to B" if distance > 0 else "B to A"
