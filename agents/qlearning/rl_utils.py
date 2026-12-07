from collections import deque

from agents.pathfinding import (
    find_escape_path,
    path_to_actions,
    safe_move_actions,
)
from agents.qlearning.voronoi import (
    CORNERED_THRESHOLD,
    VoronoiResult,
    compute_voronoi,
    is_cornered,
    min_enemy_area,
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
        key=lambda e: abs(player_cell(e)[0] - cx) +
        abs(player_cell(e)[1] - cy),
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


def _local_blast_cells(gs: Gamestate, cx: int, cy: int, radius: int) -> set[tuple[int, int]]:
    cells = {(cx, cy)}
    for dx, dy in DIRS:
        for dist in range(1, radius + 1):
            fx, fy = cx + dx * dist, cy + dy * dist
            if not (0 <= fx < gs.width and 0 <= fy < gs.height):
                break
            if gs.grid_walls[fy][fx] == Wall.CONCRETE:
                break
            cells.add((fx, fy))
            if gs.grid_walls[fy][fx] == Wall.BOX:
                break
    return cells


def can_plant_safely(
    gs: Gamestate,
    player: Player,
    timeline: WorldTimeline | None = None,
) -> bool:
    """Usa WorldTimeline + find_escape_path da develop para validar se plantar bomba não prende o agente."""
    if player.active_bombs >= player.bomb_capacity:
        return False

    cx, cy = player_cell(player)
    if any(int(b.pos.x) == cx and int(b.pos.y) == cy for b in gs.bombs):
        return False

    # Atalho exato quando não há bombas nem fogo no mapa: BFS leve até sair da cruz da bomba
    if timeline is not None and timeline.horizon == 0:
        blast = _local_blast_cells(gs, cx, cy, DEFAULT_BOMB_RADIUS)
        max_steps = (DEFAULT_BOMB_FUSE - 1) // ticks_per_cell(player)
        visited = {(cx, cy)}
        queue = deque([(cx, cy, 0)])
        while queue:
            x, y, dist = queue.popleft()
            if (x, y) not in blast:
                return True
            if dist >= max_steps:
                continue
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if (nx, ny) not in visited and is_walkable(gs, nx, ny, player):
                    visited.add((nx, ny))
                    queue.append((nx, ny, dist + 1))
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

    if tl.horizon == 0:
        # Atalho exato: sem bombas nem fogo no mapa, todo vizinho caminhável é seguro
        cx, cy = player_cell(me)
        dir_actions = [
            (Action.UP, 0, -1),
            (Action.DOWN, 0, 1),
            (Action.LEFT, -1, 0),
            (Action.RIGHT, 1, 0),
        ]
        allowed: list[Action] = [
            act
            for act, dx, dy in dir_actions
            if is_walkable(gs, cx + dx, cy + dy, me)
        ]
        allowed.append(Action.IDLE)
    else:
        allowed = safe_move_actions(tl, me)

    plant_ok = can_bomb if can_bomb is not None else can_plant_safely(
        gs, me, timeline=tl)
    if plant_ok:
        allowed.append(Action.BOMB)

    # Evita ficar parado (IDLE) à toa quando fora de perigo e há outras opções
    if not is_in_danger(me, tl) and len(allowed) > 1 and Action.IDLE in allowed:
        allowed.remove(Action.IDLE)

    if not allowed:
        allowed.append(Action.IDLE)

    return allowed


def encode_state(
    gs: Gamestate,
    player_id: int,
    timeline: WorldTimeline | None = None,
    can_bomb: bool | None = None,
    voronoi: VoronoiResult | None = None,
    include_voronoi: bool = True,
    force_cornered_false: bool = False,
) -> tuple:
    """Resume o Gamestate em uma tupla compacta usando WorldTimeline, pathfinding e (opcionalmente) Voronoi."""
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

    # 4. Caixa adjacente, bomba segura e (opcional) detecção de encurralamento (Voronoi)
    near_box = any(
        gs.grid_walls[ny][nx] == Wall.BOX
        for nx, ny in neighbors(gs, (cx, cy))
    )
    plant_ok = can_bomb if can_bomb is not None else can_plant_safely(
        gs, me, timeline=tl)

    if not include_voronoi:
        return (
            can_step_safely,
            in_danger,
            escape_dir,
            enemy_dir,
            enemy_in_blast,
            near_box,
            plant_ok,
        )

    if force_cornered_false:
        cornered = False
    else:
        v = voronoi if voronoi is not None else compute_voronoi(gs)
        cornered = is_cornered(v, player_id)

    return (
        can_step_safely,
        in_danger,
        escape_dir,
        enemy_dir,
        enemy_in_blast,
        near_box,
        plant_ok,
        cornered,
    )


DEFAULT_REWARD_PROFILE = "padrao"

REWARD_PROFILES: dict[str, dict[str, float]] = {
    "padrao": {
        "win": 150.0,
        "death": -100.0,
        "timeout": -40.0,
        "step_cost": -0.3,
        "idle_safe": -2.5,
        "bomb_enemy": 15.0,
        "bomb_box": 6.0,
        "bomb_empty": -4.0,
        "box_broken": 15.0,
        "enemy_killed": 60.0,
        "escape_danger": 1.5,
        "enter_danger": -3.0,
        "stay_danger": -0.5,
        "voronoi_escape_corner": 4.0,
        "voronoi_cornered": -2.0,
        "voronoi_trap_enemy": 8.0,
        "approach_enemy": 1.5,
        "retreat_enemy": -1.8,
    },
    "assassino": {
        "win": 200.0,
        "death": -80.0,
        "timeout": -100.0,
        "step_cost": -0.8,
        "idle_safe": -5.0,
        "bomb_enemy": 35.0,
        "bomb_box": 1.0,
        "bomb_empty": -6.0,
        "box_broken": 2.0,
        "enemy_killed": 120.0,
        "escape_danger": 1.0,
        "enter_danger": -2.0,
        "stay_danger": -0.5,
        "voronoi_escape_corner": 2.0,
        "voronoi_cornered": -2.5,
        "voronoi_trap_enemy": 20.0,
        "approach_enemy": 3.0,
        "retreat_enemy": -3.5,
    },
    "pacifista": {
        "win": 180.0,
        "death": -250.0,
        "timeout": 20.0,
        "step_cost": 0.2,
        "idle_safe": -0.5,
        "bomb_enemy": -15.0,
        "bomb_box": 1.0,
        "bomb_empty": -10.0,
        "box_broken": 0.0,
        "enemy_killed": -30.0,
        "escape_danger": 6.0,
        "enter_danger": -12.0,
        "stay_danger": -3.0,
        "voronoi_escape_corner": 6.0,
        "voronoi_cornered": -8.0,
        "voronoi_trap_enemy": 0.0,
        "approach_enemy": -2.5,
        "retreat_enemy": 2.0,
    },
    "minerador": {
        "win": 120.0,
        "death": -120.0,
        "timeout": -30.0,
        "step_cost": -0.3,
        "idle_safe": -3.0,
        "bomb_enemy": 4.0,
        "bomb_box": 20.0,
        "bomb_empty": -8.0,
        "box_broken": 30.0,
        "enemy_killed": 25.0,
        "escape_danger": 2.0,
        "enter_danger": -4.5,
        "stay_danger": -1.0,
        "voronoi_escape_corner": 3.0,
        "voronoi_cornered": -3.5,
        "voronoi_trap_enemy": 2.0,
        "approach_enemy": -0.5,
        "retreat_enemy": 0.2,
    },
    "estrategista": {
        "win": 180.0,
        "death": -150.0,
        "timeout": -50.0,
        "step_cost": -0.2,
        "idle_safe": -2.0,
        "bomb_enemy": 18.0,
        "bomb_box": 5.0,
        "bomb_empty": -5.0,
        "box_broken": 8.0,
        "enemy_killed": 70.0,
        "escape_danger": 2.5,
        "enter_danger": -6.0,
        "stay_danger": -1.2,
        "voronoi_escape_corner": 10.0,
        "voronoi_cornered": -12.0,
        "voronoi_trap_enemy": 25.0,
        "approach_enemy": 0.8,
        "retreat_enemy": -1.0,
    },
    "pirotecnico": {
        "win": 140.0,
        "death": -70.0,
        "timeout": -60.0,
        "step_cost": -0.5,
        "idle_safe": -4.0,
        "bomb_enemy": 25.0,
        "bomb_box": 18.0,
        "bomb_empty": 2.0,
        "box_broken": 18.0,
        "enemy_killed": 80.0,
        "escape_danger": 1.5,
        "enter_danger": -3.0,
        "stay_danger": -0.5,
        "voronoi_escape_corner": 2.0,
        "voronoi_cornered": -2.5,
        "voronoi_trap_enemy": 12.0,
        "approach_enemy": 2.0,
        "retreat_enemy": -2.2,
    },
    "professor": {
        "win": 150.0,
        "death": -100.0,
        "timeout": -40.0,
        "step_cost": -0.3,
        "idle_safe": -2.5,
        "bomb_enemy": 15.0,
        "bomb_box": 6.0,
        "bomb_empty": -4.0,
        "box_broken": 15.0,
        "enemy_killed": 60.0,
        "escape_danger": 1.5,
        "enter_danger": -3.0,
        "stay_danger": -0.5,
        "voronoi_escape_corner": 4.0,
        "voronoi_cornered": -2.0,
        "voronoi_trap_enemy": 8.0,
        "approach_enemy": 1.5,
        "retreat_enemy": -1.8,
    },
}


def get_reward_profile(
    profile: str | dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve um perfil de recompensa por nome ou dicionário parcial sobre o padrão."""
    base = REWARD_PROFILES[DEFAULT_REWARD_PROFILE]
    if profile is None:
        return dict(base)
    if isinstance(profile, dict):
        return {**base, **profile}

    key = profile.strip().lower()
    if key not in REWARD_PROFILES:
        valid = ", ".join(REWARD_PROFILES.keys())
        raise ValueError(
            f"Perfil de recompensa desconhecido: '{profile}'. Opções: {valid}"
        )
    return dict(REWARD_PROFILES[key])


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
    timed_out: bool = False,
    prev_my_area: int = 0,
    prev_min_enemy_area: int = 0,
    voronoi: VoronoiResult | None = None,
    use_voronoi: bool = True,
    reward_profile: str | dict[str, float] | None = None,
) -> float:
    """Calcula a recompensa da transição de um macro-passo usando o perfil escolhido."""
    w = (
        reward_profile
        if isinstance(reward_profile, dict)
        and REWARD_PROFILES[DEFAULT_REWARD_PROFILE].keys() <= reward_profile.keys()
        else get_reward_profile(reward_profile)
    )
    me = get_player(gs, player_id)

    if not me.alive:
        return w["death"]

    if gs.game_over and gs.winner_id == player_id:
        return w["win"]

    if timed_out:
        return w["timeout"]

    reward = w["step_cost"]  # Custo (ou bônus) fixo por macro-passo

    # Pune ficar parado fora de perigo
    if chosen_action == Action.IDLE and not prev_in_danger:
        reward += w["idle_safe"]

    # Incentiva (ou desencoraja) plantar bomba conforme o alvo
    if chosen_action == Action.BOMB:
        if prev_enemy_in_blast:
            reward += w["bomb_enemy"]
        elif prev_near_box:
            reward += w["bomb_box"]
        else:
            reward += w["bomb_empty"]

    # Recompensa por quebrar caixas
    boxes_broken = prev_boxes - count_boxes(gs)
    if boxes_broken > 0:
        reward += w["box_broken"] * boxes_broken

    # Recompensa por eliminar inimigos
    enemies_killed = prev_enemies - len(get_enemies(gs, player_id))
    if enemies_killed > 0:
        reward += w["enemy_killed"] * enemies_killed

    # Segurança usando WorldTimeline (peso reduzido pois safe_move_actions já protege)
    tl = timeline if timeline is not None else build_world_timeline(gs)
    now_in_danger = is_in_danger(me, tl)

    if prev_in_danger and not now_in_danger:
        reward += w["escape_danger"]
    elif now_in_danger and not prev_in_danger and chosen_action != Action.BOMB:
        reward += w["enter_danger"]
    elif now_in_danger:
        reward += w["stay_danger"]

    # Território Voronoi (quando ativado): evita ser encurralado e premia encurralar oponentes
    if use_voronoi:
        v = voronoi if voronoi is not None else compute_voronoi(gs)
        now_my_area = v.areas.get(player_id, 0)
        now_min_enemy = min_enemy_area(v, player_id)

        if prev_my_area > 0:
            if prev_my_area <= CORNERED_THRESHOLD and now_my_area > CORNERED_THRESHOLD:
                # Escapou de um encurralamento
                reward += w["voronoi_escape_corner"]
            elif now_my_area <= CORNERED_THRESHOLD - 1 and not now_in_danger:
                reward += w["voronoi_cornered"]  # Ficou/entrou encurralado

        if prev_min_enemy_area > 0 and now_min_enemy > 0:
            if now_min_enemy <= 3 and now_min_enemy < prev_min_enemy_area:
                reward += w["voronoi_trap_enemy"]  # Encurralou um inimigo

    # Reward shaping: aproximação ou fuga de inimigos quando fora de perigo
    if not prev_in_danger and not now_in_danger and prev_enemy_dist > 0:
        cx, cy = player_cell(me)
        _, now_enemy_dist = nearest_enemy_info(cx, cy, gs, player_id)
        if now_enemy_dist > 0:
            if now_enemy_dist < prev_enemy_dist:
                reward += w["approach_enemy"]
            elif now_enemy_dist > prev_enemy_dist:
                reward += w["retreat_enemy"]

    return reward
