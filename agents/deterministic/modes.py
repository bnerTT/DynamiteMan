from agents.deterministic.scoring import (
    BreakBoxesWeights,
    CollectWeights,
    PathPenaltyWeights,
    SurviveWeights,
    count_boxes_hit_by_bomb,
    make_path_penalty_fn,
    reachable_cells,
    score_box_target_cell,
    score_collect_cell,
    score_survive_cell,
)
from agents.inteligence.useCase.EuphorickAttackUseCase import EuphoricAttackUseCase
from agents.inteligence.ports.portsIn.searchInteligence import SearchInteligence
from agents.inteligence.useCase.SearchInteligenteUseCase import (
    SearchInteligenteUseCase,
)
from agents.pathfinding import (
    can_safely_plant_bomb,
    can_safely_plant_at,
    find_escape_path,
    path_to_actions,
    safe_move_actions,
    temporal_astar,
)
from agents.utils import (
    Cell,
    WorldTimeline,
    build_world_timeline,
    get_enemies,
    is_in_danger,
    player_cell,
    ticks_per_cell,
)
from core.entities.player import Player
from core.vos.action import Action
from core.vos.gamestate import Gamestate


def _first_action_from_path(path: list[Cell] | None) -> Action | None:
    if not path or len(path) < 2:
        return None
    return path_to_actions(path)[0]


def _safe_fallback_action(timeline: WorldTimeline, player: Player) -> list[Action]:
    allowed = safe_move_actions(timeline, player)
    if Action.IDLE in allowed:
        return [Action.IDLE]
    if allowed:
        return [allowed[0]]
    return [Action.IDLE]


def pick_best_survive_cell(
    gs: Gamestate,
    timeline: WorldTimeline,
    player: Player,
    enemies: list[Player] | None = None,
    weights: SurviveWeights = SurviveWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> Cell | None:
    """Escolhe a célula segura alcançável com maior pontuação defensiva."""
    enemy_list = enemies if enemies is not None else get_enemies(gs, player.id)
    horizon_dist = max_distance if max_distance is not None else weights.max_distance
    distances = reachable_cells(gs, player, max_distance=horizon_dist)

    best_cell: Cell | None = None
    best_score = float("-inf")

    for cell, dist in distances.items():
        if timeline.is_cell_ever_in_danger(cell, from_tick=0):
            continue

        score = score_survive_cell(
            gs=gs,
            player=player,
            cell=cell,
            enemies=enemy_list,
            distance=dist,
            weights=weights,
            is_current_target=(cell == current_target),
        )
        if score > best_score:
            best_score = score
            best_cell = cell

    return best_cell


def pick_best_box_target(
    gs: Gamestate,
    timeline: WorldTimeline,
    player: Player,
    enemies: list[Player] | None = None,
    blast_radius: int = 2,
    weights: BreakBoxesWeights = BreakBoxesWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> Cell | None:
    """Escolhe a melhor célula segura alcançável para plantar bomba e destruir caixas."""
    enemy_list = enemies if enemies is not None else get_enemies(gs, player.id)
    horizon_dist = max_distance if max_distance is not None else weights.max_distance
    distances = reachable_cells(gs, player, max_distance=horizon_dist)

    candidates: list[tuple[float, Cell]] = []

    for cell, dist in distances.items():
        if timeline.is_cell_ever_in_danger(cell, from_tick=0):
            continue
        if count_boxes_hit_by_bomb(gs, cell, blast_radius=blast_radius) == 0:
            continue

        score = score_box_target_cell(
            gs=gs,
            player=player,
            cell=cell,
            enemies=enemy_list,
            distance=dist,
            blast_radius=blast_radius,
            weights=weights,
            is_current_target=(cell == current_target),
        )
        candidates.append((score, cell))

    # Não insiste no alvo de maior pontuação se a bomba nele for suicida.
    origin = player_cell(player)
    for _, cell in sorted(candidates, key=lambda item: item[0], reverse=True):
        path = temporal_astar(timeline, player, origin, cell, require_safe_goal=True)
        if path is not None and can_safely_plant_at(
            timeline, player, cell, (len(path) - 1) * ticks_per_cell(player), blast_radius
        ):
            return cell
    return None


def survive_action(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline | None = None,
    weights: SurviveWeights = SurviveWeights(),
    path_weights: PathPenaltyWeights = PathPenaltyWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> list[Action]:
    """Modo SURVIVE: foge imediatamente se em perigo, ou busca o melhor abrigo defensivo."""
    if not player.alive:
        return [Action.IDLE]

    tl = timeline if timeline is not None else build_world_timeline(gs)
    enemies = get_enemies(gs, player.id)
    penalty_fn = make_path_penalty_fn(gs, tl, player, enemies, weights=path_weights)

    # 1. Emergência: célula atual está sob ameaça de fogo/bomba -> escapa já
    if is_in_danger(player, tl):
        escape_path = find_escape_path(tl, player, step_penalty_fn=penalty_fn)
        action = _first_action_from_path(escape_path)
        if action is not None:
            return [action]
        return _safe_fallback_action(tl, player)

    # 2. Modo covarde: reposiciona para a célula segura mais bem pontuada
    origin = player_cell(player)
    target = pick_best_survive_cell(
        gs,
        tl,
        player,
        enemies=enemies,
        weights=weights,
        max_distance=max_distance,
        current_target=current_target,
    )
    if target is None or target == origin:
        return [Action.IDLE]

    path = temporal_astar(
        timeline=tl,
        player=player,
        start=origin,
        goal=target,
        require_safe_goal=True,
        step_penalty_fn=penalty_fn,
    )
    action = _first_action_from_path(path)
    if action is not None:
        return [action]

    return _safe_fallback_action(tl, player)


def break_boxes_action(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline | None = None,
    blast_radius: int = 2,
    weights: BreakBoxesWeights = BreakBoxesWeights(),
    survive_weights: SurviveWeights = SurviveWeights(),
    path_weights: PathPenaltyWeights = PathPenaltyWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> list[Action]:
    """Modo BREAK_BOXES: vai até o melhor ponto adjacente a caixas e planta bomba com segurança."""
    if not player.alive:
        return [Action.IDLE]

    tl = timeline if timeline is not None else build_world_timeline(gs)

    # 1. Nunca ignora perigo imediato
    if is_in_danger(player, tl):
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    # 2. Sem bomba disponível -> aguarda em posição defensiva até a bomba explodir
    if player.active_bombs >= player.bomb_capacity:
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    enemies = get_enemies(gs, player.id)
    origin = player_cell(player)
    target = pick_best_box_target(
        gs,
        tl,
        player,
        enemies=enemies,
        blast_radius=blast_radius,
        weights=weights,
        max_distance=max_distance,
        current_target=current_target,
    )

    if target is None:
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    # 3. Já está no ponto ideal -> planta bomba se houver rota de fuga garantida
    if origin == target:
        if can_safely_plant_bomb(gs, player, blast_radius=blast_radius):
            return [Action.BOMB]
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    # 4. Navega até o ponto ideal evitando rotas perigosas
    penalty_fn = make_path_penalty_fn(gs, tl, player, enemies, weights=path_weights)
    path = temporal_astar(
        timeline=tl,
        player=player,
        start=origin,
        goal=target,
        require_safe_goal=True,
        step_penalty_fn=penalty_fn,
    )
    action = _first_action_from_path(path)
    if action is not None:
        return [action]

    return _safe_fallback_action(tl, player)


def pick_best_collect_target(
    gs: Gamestate,
    timeline: WorldTimeline,
    player: Player,
    search_use_case: SearchInteligence | None = None,
    enemies: list[Player] | None = None,
    weights: CollectWeights = CollectWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> Cell | None:
    """Usa `SearchInteligence` para localizar power-ups e escolhe o melhor alcançável e seguro."""
    finder = search_use_case if search_use_case is not None else SearchInteligenteUseCase()
    tesouros = finder.coleta(grid=gs.grid_walls, posicaoPersonagem=player.pos)
    if not tesouros:
        return None

    enemy_list = enemies if enemies is not None else get_enemies(gs, player.id)
    horizon_dist = max_distance if max_distance is not None else weights.max_distance
    distances = reachable_cells(gs, player, max_distance=horizon_dist)

    best_cell: Cell | None = None
    best_score = float("-inf")

    for tesouro in tesouros:
        cell = tesouro.coordenadas
        if cell not in distances:
            continue
        if timeline.is_cell_ever_in_danger(cell, from_tick=0):
            continue

        score = score_collect_cell(
            gs=gs,
            player=player,
            cell=cell,
            enemies=enemy_list,
            distance=distances[cell],
            weights=weights,
            is_current_target=(cell == current_target),
        )
        if score > best_score:
            best_score = score
            best_cell = cell

    return best_cell


def collect_action(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline | None = None,
    search_use_case: SearchInteligence | None = None,
    weights: CollectWeights = CollectWeights(),
    survive_weights: SurviveWeights = SurviveWeights(),
    path_weights: PathPenaltyWeights = PathPenaltyWeights(),
    max_distance: int | None = None,
    current_target: Cell | None = None,
) -> list[Action]:
    """Modo COLLECT: navega de forma segura até o melhor power-up encontrado pelo powerup-search."""
    if not player.alive:
        return [Action.IDLE]

    tl = timeline if timeline is not None else build_world_timeline(gs)

    if is_in_danger(player, tl):
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    enemies = get_enemies(gs, player.id)
    origin = player_cell(player)
    target = pick_best_collect_target(
        gs=gs,
        timeline=tl,
        player=player,
        search_use_case=search_use_case,
        enemies=enemies,
        weights=weights,
        max_distance=max_distance,
        current_target=current_target,
    )

    if target is None or target == origin:
        return survive_action(
            gs, player, timeline=tl, weights=survive_weights, path_weights=path_weights
        )

    penalty_fn = make_path_penalty_fn(gs, tl, player, enemies, weights=path_weights)
    path = temporal_astar(
        timeline=tl,
        player=player,
        start=origin,
        goal=target,
        require_safe_goal=True,
        step_penalty_fn=penalty_fn,
    )
    action = _first_action_from_path(path)
    if action is not None:
        return [action]

    return _safe_fallback_action(tl, player)


def attack_action(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline,
    attack_use_case: EuphoricAttackUseCase,
    path: list[Cell],
) -> list[Action]:
    """Modo ATTACK: delega a decisão à estratégia eufórica existente."""
    return [attack_use_case.decidir(gs, player.id, timeline=timeline, caminho=path)]
