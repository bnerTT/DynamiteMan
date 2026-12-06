from bisect import bisect_right
import math

from core.commands.gamerules import (
    STEP_SIZE,
    clone,
    is_flame,
    is_walkable,
    process_bombs,
    process_fires,
    process_sudden_death,
)
from core.commands.mapgen import build_sudden_death_spiral
from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.gamestate import Gamestate
from core.vos.walls import Wall

Cell = tuple[int, int]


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
    return max(1, math.ceil(1.0 / step - 1e-9))


class WorldTimeline:
    """Linha do tempo esparsa de Gamestates projetada por salto de eventos do motor."""

    def __init__(self, ticks: list[int], states: list[Gamestate]) -> None:
        self._ticks = ticks
        self._states = states

    @property
    def ticks(self) -> list[int]:
        return self._ticks

    @property
    def states(self) -> list[Gamestate]:
        return self._states

    @property
    def horizon(self) -> int:
        return self._ticks[-1]

    def state_at(self, tick: int) -> Gamestate:
        """Retorna o Gamestate vigente no tick relativo `tick` (>= 0)."""
        idx = bisect_right(self._ticks, max(0, tick)) - 1
        return self._states[idx]

    def states_during(self, start_tick: int, end_tick: int) -> list[Gamestate]:
        """Retorna todos os Gamestates distintos vigentes no intervalo fechado [start_tick, end_tick]."""
        if end_tick < start_tick:
            return []
        start_idx = bisect_right(self._ticks, max(0, start_tick)) - 1
        end_idx = bisect_right(self._ticks, max(0, end_tick)) - 1
        return self._states[start_idx : end_idx + 1]

    def is_safe_during(self, cell: Cell, start_tick: int, end_tick: int) -> bool:
        """True se não há fogo nem bloco de Sudden Death em `cell` no intervalo [start_tick, end_tick]."""
        x, y = cell
        return all(
            not is_flame(st, x, y) and st.grid_walls[y][x] != Wall.CONCRETE
            for st in self.states_during(start_tick, end_tick)
        )

    def is_walkable_during(
        self, cell: Cell, start_tick: int, end_tick: int, player: Player
    ) -> bool:
        """True se `player` pode pisar em `cell` durante todo o intervalo [start_tick, end_tick]."""
        x, y = cell
        return all(
            is_walkable(st, x, y, player)
            for st in self.states_during(start_tick, end_tick)
        )

    def is_cell_ever_in_danger(self, cell: Cell, from_tick: int = 0) -> bool:
        """True se `cell` tem ou terá fogo/esmagamento em algum instante a partir de `from_tick`."""
        x, y = cell
        start_idx = bisect_right(self._ticks, max(0, from_tick)) - 1
        return any(
            is_flame(st, x, y) or st.grid_walls[y][x] == Wall.CONCRETE
            for st in self._states[start_idx:]
        )


def _next_sudden_death_dt(sim: Gamestate, t: int, lookahead: int) -> int | None:
    cfg = sim.sudden_death
    if not cfg.enabled:
        return None
    spiral_len = len(build_sudden_death_spiral(sim.width, sim.height))
    if sim.sudden_death_index >= spiral_len:
        return None

    target_tick = (
        sim.sudden_death_next_tick
        if sim.sudden_death_next_tick is not None
        else cfg.start_tick
    )
    dt = max(1, target_tick - sim.current_tick)
    if t + dt > lookahead:
        return None
    return dt


def build_world_timeline(
    gs: Gamestate,
    extra_bombs: list[Bomb] | None = None,
    sudden_death_lookahead: int = 90,
) -> WorldTimeline:
    """Projeta a evolução de bombas, caixas, fogos e Sudden Death usando as regras reais do motor."""
    sim = clone(gs)
    sim.powerup_drop_rate = 0.0

    if extra_bombs:
        for b in extra_bombs:
            sim.bombs.append(
                Bomb(
                    id=b.id,
                    owner_id=b.owner_id,
                    pos=b.pos,
                    fuse_ticks=b.fuse_ticks,
                    blast_radius=b.blast_radius,
                )
            )

    ticks: list[int] = [0]
    states: list[Gamestate] = [clone(sim)]
    t = 0

    while True:
        next_bomb = min((max(1, b.fuse_ticks) for b in sim.bombs), default=None)
        next_fire = min(
            (
                sim.flames_grid[y][x] + 1
                for y in range(sim.height)
                for x in range(sim.width)
                if sim.flames_grid[y][x] >= 0
            ),
            default=None,
        )
        next_sd = _next_sudden_death_dt(sim, t, sudden_death_lookahead)

        candidates = [x for x in (next_bomb, next_fire, next_sd) if x is not None]
        if not candidates:
            break

        dt = min(candidates)

        if dt > 1:
            quiet = dt - 1
            for y in range(sim.height):
                row = sim.flames_grid[y]
                for x in range(sim.width):
                    if row[x] >= 0:
                        row[x] -= quiet
            for b in sim.bombs:
                b.fuse_ticks -= quiet

        t += dt
        sim.current_tick += dt
        process_fires(sim)
        process_bombs(sim, allow_powerup_drops=False)
        process_sudden_death(sim)

        ticks.append(t)
        states.append(clone(sim))

    return WorldTimeline(ticks, states)


def is_in_danger(
    player: Player, timeline: WorldTimeline, from_tick: int = 0
) -> bool:
    return timeline.is_cell_ever_in_danger(player_cell(player), from_tick)
