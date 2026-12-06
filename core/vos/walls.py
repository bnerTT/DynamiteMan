from enum import Enum, auto


class Wall(Enum):
    EMPTY = auto()
    CONCRETE = auto()
    BOX = auto()

    # Power-ups (nomes alinhados aos arquivos de sprite em ./src/<nome>.png)
    POWERUP_BOMB_UP = auto()   # ./src/powerup_bomb_up.png  (+1 capacidade de bomba)
    POWERUP_FIRE_UP = auto()   # ./src/powerup_fire_up.png  (+1 raio de explosão)
    POWERUP_SPEED_UP = auto()  # ./src/powerup_speed_up.png (+1 nível de velocidade)


POWERUPS = frozenset({
    Wall.POWERUP_BOMB_UP,
    Wall.POWERUP_FIRE_UP,
    Wall.POWERUP_SPEED_UP,
})

POWERUP_LIST: tuple[Wall, ...] = (
    Wall.POWERUP_BOMB_UP,
    Wall.POWERUP_FIRE_UP,
    Wall.POWERUP_SPEED_UP,
)

# Mapa pronto para carregar sprites customizados em ./src/
POWERUP_SPRITE_PATHS: dict[Wall, str] = {
    Wall.POWERUP_BOMB_UP: "./src/powerup_bomb_up.png",
    Wall.POWERUP_FIRE_UP: "./src/powerup_fire_up.png",
    Wall.POWERUP_SPEED_UP: "./src/powerup_speed_up.png",
}
