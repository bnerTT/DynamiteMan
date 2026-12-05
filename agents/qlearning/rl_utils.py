from agents.pathfinding import (
    find_escape_path,
    path_to_actions,
    safe_move_actions,
)
from agents.utils import (
    WorldTimeline,
    build_world_timeline,
    get_enemies,
    get_player,
    is_in_danger,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.commands.gamerules import is_walkable
from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall

DIRS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # UP, DOWN, LEFT, RIGHT
ACTION_TO_DIR_IDX: dict[Action, int] = {
    Action.UP: 0,
    Action.DOWN: 1,
    Action.LEFT: 2,
    Action.RIGHT: 3,
    Action.IDLE: 4,
}
DEFAULT_BOMB_FUSE = 120
DEFAULT_BOMB_RADIUS = 2


def count_boxes(gs: Gamestate) -> int:
    """Conta quantas caixas destrutíveis ainda existem no mapa."""
    return sum(
        1
        for row in gs.grid_walls
        for cell in row
        if cell == Wall.BOX
    )


def nearest_enemy_info(
    cx: int, cy: int, gs: Gamestate, player_id: int
) -> tuple[int, int]:
    """Retorna (direção_aproximada, distância_manhattan) do inimigo vivo mais próximo.
    direção: -1=nenhum, 0=cima, 1=baixo, 2=esq, 3=dir.
    """
    enemies = get_enemies(gs, player_id)
    if not enemies:
        return -1, 0

    nearest = min(
        enemies,
        key=lambda e: abs(player_cell(e)[0] - cx) + abs(player_cell(e)[1] - cy),
    )
    ex, ey = player_cell(nearest)
    dx, dy = ex - cx, ey - cy
    dist = abs(dx) + abs(dy)

    if abs(dy) >= abs(dx):
        direction = 0 if dy < 0 else 1
    else:
        direction = 2 if dx < 0 else 3

    return direction, dist


def is_enemy_in_blast_line(
    gs: Gamestate, cx: int, cy: int, player_id: int, radius: int = DEFAULT_BOMB_RADIUS
) -> bool:
    """Verifica se algum inimigo vivo seria atingido por uma bomba em (cx, cy)."""
    enemy_cells = {player_cell(e) for e in get_enemies(gs, player_id)}
    if not enemy_cells:
        return False
    if (cx, cy) in enemy_cells:
        return True

    for dx, dy in DIRS:
        for dist in range(1, radius + 1):
            fx, fy = cx + dx * dist, cy + dy * dist
            if not (0 <= fx < gs.width and 0 <= fy < gs.height):
                break
            if gs.grid_walls[fy][fx] == Wall.CONCRETE:
                break
            if (fx, fy) in enemy_cells:
                return True
            if gs.grid_walls[fy][fx] == Wall.BOX:
                break

    return False


def can_plant_safely(gs: Gamestate, player: Player) -> bool:
    """Usa WorldTimeline + find_escape_path da develop para validar se plantar bomba não prende o agente."""
    if player.active_bombs >= player.bomb_capacity:
        return False

    cx, cy = player_cell(player)
    if any(int(b.pos.x) == cx and int(b.pos.y) == cy for b in gs.bombs):
        return False

    sim_bomb = Bomb(
        id=-1,
        owner_id=player.id,
        pos=Position(float(cx), float(cy)),
        fuse_ticks=DEFAULT_BOMB_FUSE,
        blast_radius=DEFAULT_BOMB_RADIUS,
    )
    sim_timeline = build_world_timeline(gs, extra_bombs=[sim_bomb])
    return find_escape_path(sim_timeline, player) is not None


def get_safe_actions(
    gs: Gamestate,
    player_id: int,
    timeline: WorldTimeline | None = None,
    can_bomb: bool | None = None,
) -> list[Action]:
    """Reaproveita `safe_move_actions` e `find_escape_path` da develop para filtrar ações seguras."""
    me = get_player(gs, player_id)
    tl = timeline if timeline is not None else build_world_timeline(gs)

    allowed = safe_move_actions(tl, me)

    plant_ok = can_bomb if can_bomb is not None else can_plant_safely(gs, me)
    if plant_ok:
        allowed.append(Action.BOMB)

    if not allowed:
        allowed.append(Action.IDLE)

    return allowed


def encode_state(
    gs: Gamestate,
    player_id: int,
    timeline: WorldTimeline | None = None,
    can_bomb: bool | None = None,
) -> tuple:
    """Resume o Gamestate em uma tupla compacta usando WorldTimeline e pathfinding da develop."""
    me = get_player(gs, player_id)
    cx, cy = player_cell(me)
    tl = timeline if timeline is not None else build_world_timeline(gs)
    step_ticks = ticks_per_cell(me)

    # 1. Direções livres e seguras no próximo passo
    can_step_safely = tuple(
        is_walkable(gs, cx + dx, cy + dy, me)
        and tl.is_safe_during((cx + dx, cy + dy), 1, step_ticks)
        for dx, dy in DIRS
    )

    # 2. Perigo atual e primeira direção da rota de fuga temporal (A* da develop)
    in_danger = is_in_danger(me, tl)
    escape_dir = -1
    if in_danger:
        escape_path = find_escape_path(tl, me)
        if escape_path:
            escape_actions = path_to_actions(escape_path)
            if escape_actions:
                escape_dir = ACTION_TO_DIR_IDX.get(escape_actions[0], -1)
            else:
                escape_dir = 4  # Já seguro

    # 3. Direção do inimigo mais próximo e se está na linha de explosão
    enemy_dir, _ = nearest_enemy_info(cx, cy, gs, player_id)
    enemy_in_blast = is_enemy_in_blast_line(gs, cx, cy, player_id)

    # 4. Caixa adjacente e possibilidade de plantar bomba com rota de fuga
    near_box = any(
        gs.grid_walls[ny][nx] == Wall.BOX
        for nx, ny in neighbors(gs, (cx, cy))
    )
    plant_ok = can_bomb if can_bomb is not None else can_plant_safely(gs, me)

    return (
        can_step_safely,
        in_danger,
        escape_dir,
        enemy_dir,
        enemy_in_blast,
        near_box,
        plant_ok,
    )


def compute_reward(
    prev_in_danger: bool,
    prev_boxes: int,
    prev_enemies: int,
    prev_enemy_dist: int,
    prev_enemy_in_blast: bool,
    prev_near_box: bool,
    chosen_action: Action,
    gs: Gamestate,
    player_id: int,
    timeline: WorldTimeline | None = None,
) -> float:
    """Calcula a recompensa da transição de um macro-passo usando WorldTimeline."""
    me = get_player(gs, player_id)

    if not me.alive:
        return -100.0

    if gs.game_over and gs.winner_id == player_id:
        return 100.0

    reward = -0.1  # Custo fixo por tempo

    # Evita ficar parado fora de perigo
    if chosen_action == Action.IDLE and not prev_in_danger:
        reward -= 0.6

    # Incentiva plantar bomba produtiva e desestimula spam sem alvo
    if chosen_action == Action.BOMB:
        if prev_enemy_in_blast:
            reward += 4.0
        elif prev_near_box:
            reward += 2.0
        else:
            reward -= 1.5

    # Recompensa por quebrar caixas
    boxes_broken = prev_boxes - count_boxes(gs)
    if boxes_broken > 0:
        reward += 12.0 * boxes_broken

    # Recompensa por eliminar inimigos
    enemies_killed = prev_enemies - len(get_enemies(gs, player_id))
    if enemies_killed > 0:
        reward += 50.0 * enemies_killed

    # Segurança usando WorldTimeline
    tl = timeline if timeline is not None else build_world_timeline(gs)
    now_in_danger = is_in_danger(me, tl)

    if prev_in_danger and not now_in_danger:
        reward += 6.0
    elif now_in_danger and not prev_in_danger and chosen_action != Action.BOMB:
        reward -= 3.0
    elif now_in_danger:
        reward -= 0.5

    # Reward shaping: incentiva aproximação de inimigos quando fora de perigo
    if not prev_in_danger and not now_in_danger and prev_enemy_dist > 0:
        cx, cy = player_cell(me)
        _, now_enemy_dist = nearest_enemy_info(cx, cy, gs, player_id)
        if now_enemy_dist > 0:
            if now_enemy_dist < prev_enemy_dist:
                reward += 0.6
            elif now_enemy_dist > prev_enemy_dist:
                reward -= 0.8

    return reward
