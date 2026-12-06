from dataclasses import dataclass
import heapq

from agents.utils import Cell, get_player, neighbors, player_cell, ticks_per_cell
from core.commands.gamerules import MOVE_DELTAS, is_flame
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.walls import POWERUPS, Wall

CORNERED_THRESHOLD = 5


@dataclass
class VoronoiResult:
    """Resultado do particionamento de Voronoi em grafo para um Gamestate."""

    owners: dict[Cell, int]  # célula -> player_id (0 = empate/fronteira)
    areas: dict[int, int]  # player_id -> células controladas exclusivamente
    contested: int  # células alcançadas no mesmo tick por >= 2 jogadores


def compute_voronoi(
    gs: Gamestate,
    extra_blocked: set[Cell] | None = None,
    overrides: dict[int, Cell] | None = None,
) -> VoronoiResult:
    """Calcula o diagrama de Voronoi em grafo (Multi-Source Dijkstra ponderado por velocidade).

    Cada célula alcançável pertence ao jogador vivo que chega nela em menos ticks.
    Empates exatos de chegada são marcados como fronteira (`owner = 0`).
    """
    alive_players = [p for p in gs.players if p.alive]
    areas: dict[int, int] = {p.id: 0 for p in alive_players}
    if not alive_players:
        return VoronoiResult(owners={}, areas={}, contested=0)

    blocked: set[Cell] = set(extra_blocked) if extra_blocked else set()
    for b in gs.bombs:
        blocked.add((int(b.pos.x), int(b.pos.y)))

    best_time: dict[Cell, int] = {}
    owners: dict[Cell, int] = {}
    step_cost: dict[int, int] = {}

    # Heap: (tick_chegada, player_id, cell)
    heap: list[tuple[int, int, Cell]] = []

    for p in alive_players:
        start = overrides[p.id] if overrides and p.id in overrides else player_cell(p)
        step_cost[p.id] = ticks_per_cell(p)

        if start not in best_time:
            best_time[start] = 0
            owners[start] = p.id
            heapq.heappush(heap, (0, p.id, start))
        elif best_time[start] == 0 and owners[start] != p.id:
            owners[start] = 0

    while heap:
        t, pid, cell = heapq.heappop(heap)
        if t > best_time[cell]:
            continue
        propagate_owner = owners[cell]
        if propagate_owner != pid and propagate_owner != 0:
            continue

        next_t = t + step_cost[pid]
        for nx, ny in neighbors(gs, cell):
            nxt = (nx, ny)
            if (
                gs.grid_walls[ny][nx] != Wall.EMPTY
                and gs.grid_walls[ny][nx] not in POWERUPS
            ):
                continue
            if nxt in blocked or is_flame(gs, nx, ny):
                continue

            prev_t = best_time.get(nxt)
            if prev_t is None or next_t < prev_t:
                best_time[nxt] = next_t
                owners[nxt] = propagate_owner
                heapq.heappush(heap, (next_t, pid, nxt))
            elif next_t == prev_t and owners[nxt] != propagate_owner:
                owners[nxt] = 0

    contested = 0
    for owner in owners.values():
        if owner == 0:
            contested += 1
        elif owner in areas:
            areas[owner] += 1

    return VoronoiResult(owners=owners, areas=areas, contested=contested)


def is_cornered(
    voronoi: VoronoiResult,
    player_id: int,
    threshold: int = CORNERED_THRESHOLD,
) -> bool:
    """True se o jogador controla poucas células exclusivas (sendo encurralado)."""
    return voronoi.areas.get(player_id, 0) <= threshold


def min_enemy_area(voronoi: VoronoiResult, player_id: int) -> int:
    """Retorna o menor território Voronoi entre os inimigos vivos (ou 0 se não houver)."""
    enemy_areas = [area for pid, area in voronoi.areas.items() if pid != player_id]
    return min(enemy_areas) if enemy_areas else 0


def voronoi_advantage(voronoi: VoronoiResult, player_id: int) -> int:
    """Diferença de território (minha área - maior área inimiga). Imune à paridade par/ímpar do grid."""
    my_area = voronoi.areas.get(player_id, 0)
    enemy_max = max(
        (area for pid, area in voronoi.areas.items() if pid != player_id),
        default=0,
    )
    return my_area - enemy_max


def best_territory_action(
    gs: Gamestate,
    player_id: int,
    allowed: list[Action],
    min_gain: int = 1,
) -> Action | None:
    """Escolhe o movimento seguro que mais melhora a vantagem territorial de Voronoi (fuga de cerco).

    Usa `voronoi_advantage` (minha_area - maior_area_inimiga) para evitar distorção de
    paridade par/ímpar em empates de distância de Manhattan.
    Retorna `None` se nenhum movimento melhorar a vantagem em pelo menos `min_gain`.
    """
    me = get_player(gs, player_id)
    cx, cy = player_cell(me)
    curr_voronoi = compute_voronoi(gs)
    curr_adv = voronoi_advantage(curr_voronoi, player_id)

    best_act: Action | None = None
    best_score: tuple[int, int] | None = None

    for act in allowed:
        if act not in MOVE_DELTAS:
            continue
        dx, dy, _ = MOVE_DELTAS[act]
        nxt = (cx + dx, cy + dy)
        v = compute_voronoi(gs, overrides={player_id: nxt})
        adv = voronoi_advantage(v, player_id)
        if adv < curr_adv + min_gain:
            continue
        score = (adv, v.areas.get(player_id, 0))
        if best_score is None or score > best_score:
            best_score = score
            best_act = act

    return best_act


def _reachable_area(gs: Gamestate, start: Cell, blocked: set[Cell]) -> int:
    """Conta quantas células vazias são alcançáveis a partir de `start` dado um conjunto de bloqueios."""
    visited = {start}
    queue = [start]
    idx = 0
    while idx < len(queue):
        curr = queue[idx]
        idx += 1
        for nx, ny in neighbors(gs, curr):
            nxt = (nx, ny)
            if nxt in visited or nxt in blocked:
                continue
            if (
                (gs.grid_walls[ny][nx] != Wall.EMPTY and gs.grid_walls[ny][nx] not in POWERUPS)
                or is_flame(gs, nx, ny)
            ):
                continue
            visited.add(nxt)
            queue.append(nxt)
    return len(visited)


def voronoi_traps_enemy(
    gs: Gamestate,
    player_id: int,
    trap_threshold: int = 3,
) -> bool:
    """True se plantar uma bomba na célula atual encurrala algum inimigo em <= trap_threshold células."""
    me = get_player(gs, player_id)
    curr = player_cell(me)
    base_blocked: set[Cell] = {(int(b.pos.x), int(b.pos.y)) for b in gs.bombs}
    with_bomb_blocked = base_blocked | {curr}

    for p in gs.players:
        if not p.alive or p.id == player_id:
            continue
        ecell = player_cell(p)
        area_before = _reachable_area(gs, ecell, base_blocked)
        area_after = _reachable_area(gs, ecell, with_bomb_blocked)
        if area_after <= trap_threshold and area_after < area_before:
            return True

    return False
