import heapq
from typing import Callable

from agents.utils import (
    Cell,
    WorldTimeline,
    build_world_timeline,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.commands.gamerules import MOVE_DELTAS, clone
from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.position import Position

DELTA_TO_ACTION: dict[tuple[int, int], Action] = {
    (dx, dy): action for action, (dx, dy, _) in MOVE_DELTAS.items()
}
DELTA_TO_ACTION[(0, 0)] = Action.IDLE


def _make_virtual_player(player: Player, cell: Cell) -> Player:
    vp = Player()
    vp.id = player.id
    vp.pos = Position(float(cell[0]), float(cell[1]))
    vp.speed = player.speed
    vp.alive = True
    return vp


def _can_transition(
    timeline: WorldTimeline,
    player: Player,
    curr: Cell,
    nxt: Cell,
    t: int,
    step_ticks: int,
) -> bool:
    """Valida se o jogador pode ir de `curr` para `nxt` (ou esperar) entre `t` e `t + step_ticks`."""
    t_next = t + step_ticks

    if nxt == curr:
        return timeline.is_safe_during(curr, t + 1, t_next)

    mid = t + (step_ticks + 1) // 2
    if not timeline.is_safe_during(curr, t + 1, mid):
        return False
    if not timeline.is_safe_during(nxt, mid, t_next):
        return False

    vp = _make_virtual_player(player, curr)
    return timeline.is_walkable_during(nxt, t + 1, t_next, vp)


def _search_temporal(
    timeline: WorldTimeline,
    player: Player,
    start: Cell,
    goal_fn: Callable[[Cell, int], bool],
    heuristic_fn: Callable[[Cell], int],
    start_tick: int = 0,
    max_ticks: int | None = None,
    step_penalty_fn: Callable[[Cell, int], float] | None = None,
) -> list[Cell] | None:
    """Busca A* no grafo espaço-tempo `(cell, tick)` sobre uma `WorldTimeline`.

    `step_penalty_fn(cell, tick)` opcional adiciona uma penalidade não-negativa
    ao custo `g` ao entrar em `cell` no instante `tick`, sem alterar o tempo real
    `t` usado para validar colisões e explosões na `WorldTimeline`.
    """
    if not timeline.is_safe_during(start, start_tick, start_tick):
        return None

    gs0 = timeline.state_at(0)
    step_ticks = ticks_per_cell(player)
    horizon = timeline.horizon

    if max_ticks is None:
        max_ticks = max(start_tick, horizon) + (gs0.width + gs0.height) * step_ticks

    def state_key(cell: Cell, t: int) -> tuple[Cell, int]:
        return (cell, t if t < horizon else horizon)

    start_key = state_key(start, start_tick)
    best_g: dict[tuple[Cell, int], float] = {start_key: float(start_tick)}
    came_from: dict[tuple[Cell, int], tuple[Cell, int] | None] = {start_key: None}

    # Heap entries: (f, g, counter, t, cell, key)
    counter = 0
    start_g = float(start_tick)
    open_heap: list[tuple[float, float, int, int, Cell, tuple[Cell, int]]] = [
        (start_g + heuristic_fn(start), start_g, counter, start_tick, start, start_key)
    ]

    while open_heap:
        _, g, _, t, curr, curr_key = heapq.heappop(open_heap)

        if g > best_g.get(curr_key, float("inf")):
            continue

        if goal_fn(curr, t):
            path: list[Cell] = []
            node: tuple[Cell, int] | None = curr_key
            while node is not None:
                path.append(node[0])
                node = came_from[node]
            path.reverse()
            return path

        t_next = t + step_ticks
        if t_next > max_ticks:
            continue

        candidates = neighbors(gs0, curr)
        # Só faz sentido esperar parado enquanto ainda existem eventos futuros no mapa
        if t < horizon:
            candidates.append(curr)

        for nxt in candidates:
            if not _can_transition(timeline, player, curr, nxt, t, step_ticks):
                continue

            penalty = max(0.0, step_penalty_fn(nxt, t_next)) if step_penalty_fn else 0.0
            g_next = g + step_ticks + penalty
            nxt_key = state_key(nxt, t_next)
            if g_next < best_g.get(nxt_key, float("inf")):
                best_g[nxt_key] = g_next
                came_from[nxt_key] = curr_key
                counter += 1
                f = g_next + heuristic_fn(nxt)
                heapq.heappush(open_heap, (f, g_next, counter, t_next, nxt, nxt_key))

    return None


def temporal_astar(
    timeline: WorldTimeline,
    player: Player,
    start: Cell,
    goal: Cell,
    start_tick: int = 0,
    require_safe_goal: bool = False,
    max_ticks: int | None = None,
    step_penalty_fn: Callable[[Cell, int], float] | None = None,
) -> list[Cell] | None:
    """Encontra o caminho temporal mais rápido e seguro de `start` até `goal`.

    Retorna a sequência de células visitadas a cada macro-passo (células repetidas
    consecutivas indicam espera / `Action.IDLE`), ou `None` se não houver caminho.
    """
    step_ticks = ticks_per_cell(player)
    gx, gy = goal

    def goal_fn(cell: Cell, t: int) -> bool:
        if cell != goal:
            return False
        if require_safe_goal:
            return not timeline.is_cell_ever_in_danger(cell, from_tick=t)
        return True

    def heuristic_fn(cell: Cell) -> int:
        return (abs(cell[0] - gx) + abs(cell[1] - gy)) * step_ticks

    return _search_temporal(
        timeline=timeline,
        player=player,
        start=start,
        goal_fn=goal_fn,
        heuristic_fn=heuristic_fn,
        start_tick=start_tick,
        max_ticks=max_ticks,
        step_penalty_fn=step_penalty_fn,
    )


def find_escape_path(
    timeline: WorldTimeline,
    player: Player,
    start: Cell | None = None,
    start_tick: int = 0,
    max_ticks: int | None = None,
    step_penalty_fn: Callable[[Cell, int], float] | None = None,
) -> list[Cell] | None:
    """Encontra o caminho mais rápido até qualquer célula segura pelo resto da timeline."""
    origin = start if start is not None else player_cell(player)

    return _search_temporal(
        timeline=timeline,
        player=player,
        start=origin,
        goal_fn=lambda cell, t: not timeline.is_cell_ever_in_danger(cell, from_tick=t),
        heuristic_fn=lambda _: 0,
        start_tick=start_tick,
        max_ticks=max_ticks,
        step_penalty_fn=step_penalty_fn,
    )


def path_to_actions(path: list[Cell]) -> list[Action]:
    """Converte um caminho de células retornado pelo A* temporal em sequência de `Action`."""
    actions: list[Action] = []
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        delta = (x2 - x1, y2 - y1)
        if delta not in DELTA_TO_ACTION:
            raise ValueError(
                f"Passo inválido no caminho: ({x1}, {y1}) -> ({x2}, {y2})."
            )
        actions.append(DELTA_TO_ACTION[delta])
    return actions


def find_action_sequence(
    timeline: WorldTimeline,
    player: Player,
    goal: Cell,
    start: Cell | None = None,
    start_tick: int = 0,
    require_safe_goal: bool = False,
    max_ticks: int | None = None,
) -> list[Action] | None:
    """Atalho que executa `temporal_astar` e devolve diretamente a lista de ações."""
    origin = start if start is not None else player_cell(player)
    path = temporal_astar(
        timeline=timeline,
        player=player,
        start=origin,
        goal=goal,
        start_tick=start_tick,
        require_safe_goal=require_safe_goal,
        max_ticks=max_ticks,
    )
    if path is None:
        return None
    return path_to_actions(path)


def safe_move_actions(
    timeline: WorldTimeline,
    player: Player,
    start: Cell | None = None,
    start_tick: int = 0,
) -> list[Action]:
    """Action masking: retorna as ações de movimento/espera que garantem sobrevivência."""
    origin = start if start is not None else player_cell(player)
    step_ticks = ticks_per_cell(player)
    gs0 = timeline.state_at(0)
    safe: list[Action] = []

    candidates: list[tuple[Action, Cell]] = [(Action.IDLE, origin)]
    for action, (dx, dy, _) in MOVE_DELTAS.items():
        nx, ny = origin[0] + dx, origin[1] + dy
        if 0 <= nx < gs0.width and 0 <= ny < gs0.height:
            candidates.append((action, (nx, ny)))

    for action, nxt in candidates:
        if not _can_transition(timeline, player, origin, nxt, start_tick, step_ticks):
            continue
        if (
            find_escape_path(
                timeline=timeline,
                player=player,
                start=nxt,
                start_tick=start_tick + step_ticks,
            )
            is not None
        ):
            safe.append(action)

    return safe


def can_safely_plant_bomb(
    gs: Gamestate,
    player: Player,
    start_tick: int = 0,
    bomb_action_ticks: int = 1,
    fuse_ticks: int = 120,
    blast_radius: int | None = None,
) -> bool:
    """True se `player` pode plantar uma bomba agora e ainda possui rota de fuga."""
    if not player.alive or player.active_bombs >= player.bomb_capacity:
        return False

    bx, by = player_cell(player)
    if any(int(b.pos.x) == bx and int(b.pos.y) == by for b in gs.bombs):
        return False

    radius = blast_radius if blast_radius is not None else player.blast_radius
    hypothetical = Bomb(
        id=-1,
        owner_id=player.id,
        pos=Position(bx, by),
        fuse_ticks=fuse_ticks,
        blast_radius=radius,
    )
    timeline = build_world_timeline(gs, extra_bombs=[hypothetical])

    if bomb_action_ticks > 0 and not timeline.is_safe_during(
        (bx, by), start_tick + 1, start_tick + bomb_action_ticks
    ):
        return False

    return (
        find_escape_path(
            timeline=timeline,
            player=player,
            start=(bx, by),
            start_tick=start_tick + bomb_action_ticks,
        )
        is not None
    )


def can_safely_plant_at(
    timeline: WorldTimeline, player: Player, cell: Cell, arrival_tick: int,
    blast_radius: int | None = None,
) -> bool:
    """Avalia uma bomba no destino, usando o estado previsto na chegada."""
    gs = clone(timeline.state_at(arrival_tick))
    # A timeline armazena apenas eventos; desconta o tempo desde o último evento.
    elapsed = arrival_tick - max(t for t in timeline.ticks if t <= arrival_tick)
    gs.current_tick += elapsed
    for b in gs.bombs:
        b.fuse_ticks -= elapsed
    for row in gs.flames_grid:
        for x, duration in enumerate(row):
            if duration >= 0:
                row[x] = max(-1, duration - elapsed)
    virtual = next(p for p in gs.players if p.id == player.id)
    virtual.pos = Position(*cell)
    if not timeline.is_safe_during(cell, arrival_tick, arrival_tick):
        return False
    return can_safely_plant_bomb(gs, virtual, blast_radius=blast_radius)


def safe_actions(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline | None = None,
    start_tick: int = 0,
) -> list[Action]:
    """Action masking completo para IA: movimentos seguros, IDLE e Action.BOMB."""
    tl = timeline if timeline is not None else build_world_timeline(gs)
    allowed = safe_move_actions(tl, player, start_tick=start_tick)
    if can_safely_plant_bomb(gs, player, start_tick=start_tick):
        allowed.append(Action.BOMB)
    return allowed


def check_mate(
    gs: Gamestate,
    bomb_position: Position | Cell,
    target_player: Player,
    fuse_ticks: int = 120,
    blast_radius: int = 2,
    start_tick: int = 0,
) -> bool:
    """True se plantar uma bomba em `bomb_position` deixa `target_player` sem fuga."""
    if not target_player.alive:
        return False

    if isinstance(bomb_position, Position):
        bx, by = bomb_position.grid()
    else:
        bx, by = bomb_position

    extra_bombs: list[Bomb] | None = None
    if not any(int(b.pos.x) == bx and int(b.pos.y) == by for b in gs.bombs):
        extra_bombs = [
            Bomb(
                id=-1,
                owner_id=-1,
                pos=Position(bx, by),
                fuse_ticks=fuse_ticks,
                blast_radius=blast_radius,
            )
        ]

    timeline = build_world_timeline(gs, extra_bombs=extra_bombs)
    return find_escape_path(timeline, target_player, start_tick=start_tick) is None

