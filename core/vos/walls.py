from enum import Enum, auto


class Wall(Enum):
    EMPTY = auto()
    CONCRETE = auto()
    BOX = auto()

    POWERUP_HIP_O1 = auto()
    POWERUP_HIP_O2 = auto()
    POWERUP_HIP_O3 = auto()


POWERUPS = frozenset({
    Wall.POWERUP_HIP_O1,
    Wall.POWERUP_HIP_O2,
    Wall.POWERUP_HIP_O3,
})
