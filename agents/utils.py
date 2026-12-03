import math

from core.commands.gamerules import FIRE_DURATION_TICKS, STEP_SIZE
from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.gamestate import Gamestate
from core.vos.walls import Wall

Cell = tuple[int, int]
DangerMap = dict[Cell, tuple[int, int]]


def get_player(gs: Gamestate, player_id: int) -> Player:
    for p in gs.players:
        if p.id == player_id:
            return p
    raise ValueError(f"Player com id {player_id} não encontrado.")


def get_enemies(gs: Gamestate, player_id: int) -> list[Player]:
    return [p for p in gs.players if p.alive and p.id != player_id]


def player_cell(player: Player) -> Cell:
    return player.pos.grid()


def is_centered(player: Player, eps: float = 0.01) -> bool:
    gx, gy = player.pos.grid()
    return abs(player.pos.x - gx) <= eps and abs(player.pos.y - gy) <= eps


def neighbors(gs: Gamestate, cell: Cell) -> list[Cell]:
    x, y = cell
    candidates = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]
    return [
        (nx, ny) for nx, ny in candidates if 0 <= nx < gs.width and 0 <= ny < gs.height
    ]


def ticks_per_cell(player: Player) -> int:
    step = STEP_SIZE * player.speed
    return math.ceil(1.0 / step)


def blast_cells(gs: Gamestate, origin: Cell, radius: int) -> set[Cell]:
    ox, oy = origin
    cells: set[Cell] = {(ox, oy)}

    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        for dist in range(1, radius + 1):
            fx = ox + dx * dist
            fy = oy + dy * dist

            if not (0 <= fx < gs.width and 0 <= fy < gs.height):
                break
            if gs.grid_walls[fy][fx] == Wall.CONCRETE:
                break

            cells.add((fx, fy))

            if gs.grid_walls[fy][fx] == Wall.BOX:
                break

    return cells


def bomb_explosion_times(
    gs: Gamestate, extra_bombs: list[Bomb] | None = None
) -> dict[int, int]:

    bombs = list(gs.bombs)
    if extra_bombs:
        bombs.extend(extra_bombs)

    times: dict[int, int] = {b.id: max(0, b.fuse_ticks) for b in bombs}
    blasts: dict[int, set[Cell]] = {
        b.id: blast_cells(gs, (int(b.pos.x), int(b.pos.y)), b.blast_radius)
        for b in bombs
    }

    changed = True
    while changed:
        changed = False
        for b1 in bombs:
            t1 = times[b1.id]
            for b2 in bombs:
                if b1.id == b2.id:
                    continue
                b2_cell = (int(b2.pos.x), int(b2.pos.y))
                if b2_cell in blasts[b1.id] and t1 < times[b2.id]:
                    times[b2.id] = t1
                    changed = True

    return times


def build_danger_map(gs: Gamestate, extra_bombs: list[Bomb] | None = None) -> DangerMap:
    danger: DangerMap = {}

    def add_window(cell: Cell, start: int, end: int) -> None:
        if cell in danger:
            old_start, old_end = danger[cell]
            danger[cell] = (min(old_start, start), max(old_end, end))
        else:
            danger[cell] = (start, end)

    for y in range(gs.height):
        for x in range(gs.width):
            ticks_left = gs.flames_grid[y][x]
            if ticks_left >= 0:
                add_window((x, y), 0, ticks_left + 1)

    bombs = list(gs.bombs)

    if extra_bombs:
        bombs.extend(extra_bombs)

    exp_times = bomb_explosion_times(gs, extra_bombs)

    for b in bombs:
        t_exp = exp_times[b.id]
        t_end = t_exp + FIRE_DURATION_TICKS + 1
        origin = (int(b.pos.x), int(b.pos.y))

        for cell in blast_cells(gs, origin, b.blast_radius):
            add_window(cell, t_exp, t_end)

    return danger


def is_safe_during(danger: DangerMap, cell: Cell, arrive: int, stay: int) -> bool:
    if cell not in danger:
        return True
    start, end = danger[cell]
    return (arrive + stay) < start or arrive > end


def is_in_danger(player: Player, danger: DangerMap) -> bool:
    return player_cell(player) in danger
