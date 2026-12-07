from core.ports.controller import Controller
from core.vos.direction import Direction
from core.vos.position import Position


class Player:
    id: int
    pos: Position
    facing: Direction
    alive: bool = True
    speed: float = 0.7692
    bomb_capacity: int = 1
    active_bombs: int = 0
    blast_radius: int = 2
    speed_powerups: int = 0
    controller: Controller