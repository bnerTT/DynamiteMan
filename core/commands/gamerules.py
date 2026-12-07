# def clone() -> GameState
# def reset_tick_cache()
import math
import random

from core.commands.mapgen import build_sudden_death_spiral
from core.commands.physhics import intersects, is_inside_map
from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import POWERUP_LIST, POWERUPS, Wall

MOVE_DELTAS = {
    Action.UP: (0, -1, Direction.DOWN),
    Action.DOWN: (0, 1, Direction.UP),
    Action.LEFT: (-1, 0, Direction.LEFT),
    Action.RIGHT: (1, 0, Direction.RIGHT),
}

STEP_SIZE = 0.1
CORNER_TOLERANCE = 0.45
FIRE_DURATION_TICKS = 20  # Casa com os 10 sprites de explosão do Graphic

# Progressão de velocidade definida diretamente em ticks por célula:
# +0: 13t (0.77x), +1: 11t (0.91x), +2: 10t (1.00x), +3: 8t (1.25x),
# +4: 7t (1.43x),  +5: 6t (1.67x),  +6 (teto): 5t (2.00x)
SPEED_TICKS_TIERS: tuple[int, ...] = (13, 11, 10, 8, 7, 6, 5)
SPEED_TIERS: tuple[float, ...] = tuple(
    1.0 / (STEP_SIZE * t) for t in SPEED_TICKS_TIERS
)
BASE_SPEED: float = SPEED_TIERS[0]


def apply_powerup(player: Player, powerup: Wall) -> None:
    """Aplica o efeito real do power-up coletado ao jogador."""
    if powerup == Wall.POWERUP_BOMB_UP:
        player.bomb_capacity += 1
    elif powerup == Wall.POWERUP_FIRE_UP:
        player.blast_radius += 1
    elif powerup == Wall.POWERUP_SPEED_UP:
        player.speed_powerups += 1
        tier_idx = min(player.speed_powerups, len(SPEED_TIERS) - 1)
        player.speed = SPEED_TIERS[tier_idx]


def apply_starting_buffs(
    player: Player,
    extra_bombs: int = 0,
    extra_fire: int = 0,
    extra_speed: int = 0,
) -> None:
    """Aplica power-ups iniciais em um jogador/bot (útil para treino em desvantagem)."""
    for _ in range(max(0, extra_bombs)):
        apply_powerup(player, Wall.POWERUP_BOMB_UP)
    for _ in range(max(0, extra_fire)):
        apply_powerup(player, Wall.POWERUP_FIRE_UP)
    for _ in range(max(0, extra_speed)):
        apply_powerup(player, Wall.POWERUP_SPEED_UP)


def is_flame(gs: Gamestate, x: int, y: int) -> bool:
    if not (0 <= x < gs.width and 0 <= y < gs.height):
        return False
    return gs.flames_grid[y][x] >= 0


# Diminui o tempo do fogo ativo até apagar (-1)
def process_fires(gs: Gamestate) -> None:
    for y in range(gs.height):
        for x in range(gs.width):
            if gs.flames_grid[y][x] >= 0:
                gs.flames_grid[y][x] -= 1


# Gera a explosão em cruz, destrói caixas e devolve capacidade ao dono
def explode_bomb(gs: Gamestate, bomb: Bomb, allow_powerup_drops: bool = True) -> None:

    # Devolve 1 bomba para o jogador dono poder plantar de novo
    for p in gs.players:
        if p.id == bomb.owner_id:
            p.active_bombs = max(0, p.active_bombs - 1)
            break
    bx, by = int(bomb.pos.x), int(bomb.pos.y)
    gs.flames_grid[by][bx] = FIRE_DURATION_TICKS

    # Espalha o fogo nas 4 direções (cima, baixo, esquerda, direita)
    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        for dist in range(1, bomb.blast_radius + 1):
            fx = bx + dx * dist
            fy = by + dy * dist
            if not (0 <= fx < gs.width and 0 <= fy < gs.height):
                break

            # Concreto bloqueia a explosão
            if gs.grid_walls[fy][fx] == Wall.CONCRETE:
                break
            gs.flames_grid[fy][fx] = FIRE_DURATION_TICKS

            # Reação em cadeia: se atingir outra bomba, ela explode junto
            for other in gs.bombs:
                if int(other.pos.x) == fx and int(other.pos.y) == fy:
                    other.fuse_ticks = 0

            # Caixa é destruída (com chance parametrizável de dropar power-up) e segura a chama
            if gs.grid_walls[fy][fx] == Wall.BOX:
                if (
                    allow_powerup_drops
                    and gs.powerup_drop_rate > 0.0
                    and random.random() < gs.powerup_drop_rate
                ):
                    gs.grid_walls[fy][fx] = random.choice(POWERUP_LIST)
                else:
                    gs.grid_walls[fy][fx] = Wall.EMPTY
                break


# Reduz os ticks das bombas e explode as que chegaram a 0
def process_bombs(gs: Gamestate, allow_powerup_drops: bool = True) -> None:

    for b in gs.bombs:
        b.fuse_ticks -= 1

    # Loop while garante que bombas em reação em cadeia explodam no mesmo tick
    while True:
        exploding = [b for b in gs.bombs if b.fuse_ticks <= 0]
        if not exploding:
            break
        for b in exploding:
            gs.bombs.remove(b)
            explode_bomb(gs, b, allow_powerup_drops=allow_powerup_drops)


def process_sudden_death(gs: Gamestate) -> bool:
    """Processa o fechamento em espiral do Sudden Death e o tempo máximo da partida.

    Retorna True se algum jogador foi esmagado neste tick.
    """
    cfg = gs.sudden_death
    if not cfg.enabled:
        return False

    if cfg.max_ticks > 0 and gs.current_tick >= cfg.max_ticks:
        alive_ids = [p.id for p in gs.players if p.alive]
        gs.game_over = True
        gs.winner_id = alive_ids[0] if len(alive_ids) == 1 else None
        return False

    if gs.current_tick < cfg.start_tick:
        return False

    spiral = build_sudden_death_spiral(gs.width, gs.height)
    if gs.sudden_death_index >= len(spiral):
        return False

    if gs.sudden_death_next_tick is None:
        gs.sudden_death_next_tick = cfg.start_tick

    someone_crushed = False

    while (
        gs.sudden_death_index < len(spiral)
        and gs.sudden_death_next_tick is not None
        and gs.current_tick >= gs.sudden_death_next_tick
    ):
        sx, sy, ring = spiral[gs.sudden_death_index]
        gs.grid_walls[sy][sx] = Wall.CONCRETE
        gs.flames_grid[sy][sx] = -1

        # Remove bombas esmagadas pelo bloco e devolve capacidade ao dono
        remaining_bombs: list[Bomb] = []
        for b in gs.bombs:
            if int(b.pos.x) == sx and int(b.pos.y) == sy:
                for p in gs.players:
                    if p.id == b.owner_id:
                        p.active_bombs = max(0, p.active_bombs - 1)
                        break
            else:
                remaining_bombs.append(b)
        gs.bombs = remaining_bombs

        # Esmaga jogadores que estiverem na célula
        for p in gs.players:
            if not p.alive:
                continue
            px, py = p.pos.grid()
            if px == sx and py == sy:
                p.alive = False
                someone_crushed = True

        gs.sudden_death_ring = ring
        gs.sudden_death_index += 1

        if gs.sudden_death_index < len(spiral):
            _, _, next_ring = spiral[gs.sudden_death_index]
            if next_ring > ring:
                # Pausa entre um anel/frame completo e o próximo anel interno
                delay = max(1, cfg.ring_pause_ticks)
            else:
                # Velocidade dentro do anel (acelera progressivamente por anel)
                scaled = int(round(cfg.cell_interval_ticks * (cfg.speedup_factor ** ring)))
                delay = max(cfg.min_cell_interval_ticks, scaled)
            gs.sudden_death_next_tick += delay
        else:
            gs.sudden_death_next_tick = None

    return someone_crushed


def is_walkable(gs: Gamestate, x: int, y: int, player: Player | None = None) -> bool:
    newPos = Position(x, y)

    if player is None:
        return False

    # Fora do mapa
    if not is_inside_map(gs, newPos):
        return False

    # Se tem parede no caminho (power-ups são caminháveis)
    if gs.grid_walls[y][x] != Wall.EMPTY and gs.grid_walls[y][x] not in POWERUPS:
        return False

    # Verifica se pretende pisar em uma bomba.
    if any(intersects(b.pos, newPos) for b in gs.bombs):
        # Ja estava pisando nessa bomba (Nao saiu do quadrado da bomba)? Se sim, pode andar.
        return intersects(player.pos, newPos)

    # Jogadores podem se atravessar livremente (não bloqueiam uns aos outros)
    return True


def _advance_axis(coord: float, delta: int, step: float, max_coord: int) -> float:
    """Avança `coord` em `delta * step` fazendo snap exato ao atingir/cruzar o centro de um tile."""
    raw = round(coord + delta * step, 6)
    if delta > 0:
        next_center = float(math.floor(coord + 1e-6) + 1)
        if coord < next_center <= raw + 1e-3:
            raw = next_center
    else:
        next_center = float(math.ceil(coord - 1e-6) - 1)
        if raw - 1e-3 <= next_center < coord:
            raw = next_center
    return max(0.0, min(float(max_coord), raw))


# Verifica se é possível fazer aquela movimentação
def try_move(gs: Gamestate, player: Player, dx: int, dy: int) -> bool:

    step = STEP_SIZE * player.speed
    x, y = player.pos.x, player.pos.y

    if dx != 0:
        new_x = _advance_axis(x, dx, step, gs.width - 1)
        check_x = math.ceil(new_x) if dx > 0 else math.floor(new_x)
        top_y, bottom_y = math.floor(y), math.ceil(y)

        if is_walkable(gs, check_x, top_y, player) and is_walkable(
            gs, check_x, bottom_y, player
        ):
            player.pos = Position(new_x, y)
            return True

        nearest_y = round(y)

        if abs(y - nearest_y) <= CORNER_TOLERANCE and is_walkable(
            gs, check_x, nearest_y, player
        ):
            if abs(y - nearest_y) <= step:
                player.pos = Position(new_x, float(nearest_y))
            else:
                slide_y = round(y + (step if nearest_y > y else -step), 4)
                player.pos = Position(x, slide_y)
            return True

    elif dy != 0:
        new_y = _advance_axis(y, dy, step, gs.height - 1)
        check_y = math.ceil(new_y) if dy > 0 else math.floor(new_y)
        left_x, right_x = math.floor(x), math.ceil(x)

        if is_walkable(gs, left_x, check_y, player) and is_walkable(
            gs, right_x, check_y, player
        ):
            player.pos = Position(x, new_y)
            return True

        nearest_x = round(x)
        if abs(x - nearest_x) <= CORNER_TOLERANCE and is_walkable(
            gs, nearest_x, check_y, player
        ):
            if abs(x - nearest_x) <= step:
                player.pos = Position(float(nearest_x), new_y)
            else:
                slide_x = round(x + (step if nearest_x > x else -step), 3)
                player.pos = Position(slide_x, y)
            return True
    return False


def plant_bomb(gs: Gamestate, player: Player) -> None:

    # Não planta se o jogador tiver mais bombas ativas do que capacidade
    if player.active_bombs >= player.bomb_capacity:
        return

    bx, by = player.pos.grid()

    # Não planta se já existir bomba nessa célula
    if any(b.pos.x == bx and b.pos.y == by for b in gs.bombs):
        return

    gs.bombs.append(
        Bomb(
            id=gs.current_tick,
            owner_id=player.id,
            pos=Position(bx, by),
            fuse_ticks=120,
            blast_radius=player.blast_radius,
        )
    )
    player.active_bombs += 1


def apply_tick(gs: Gamestate, actions_by_player: dict[int, list[Action]]) -> None:
    gs.current_tick += 1

    process_fires(gs)
    process_bombs(gs)
    someone_died = process_sudden_death(gs)

    if gs.game_over:
        return

    for player in gs.players:
        if not player.alive:
            continue

        # Isso aqui é uma função que devolve o valor associado ao player.id, caso não seja cumprido o requisito, ou seja, não tenha nenhuma ação, ele devolve IDLE, que é ficar parado.
        # Uma ação vai vir nessa estrutura: {PlayerId = 1: [ACTION = Action.IDLE]}
        actions = actions_by_player.get(player.id, [Action.IDLE])

        move_actions = [a for a in actions if a in MOVE_DELTAS]

        move_actions.sort(key=lambda a: MOVE_DELTAS[a][2] == player.facing)

        for action in move_actions:
            dx, dy, direction = MOVE_DELTAS[action]
            player.facing = direction
            if try_move(gs, player, dx, dy):
                break

        if Action.BOMB in actions:
            plant_bomb(gs, player)

        px, py = player.pos.grid()
        if is_flame(gs, px, py):
            player.alive = False
            someone_died = True
        elif (
            abs(player.pos.x - px) <= 0.01
            and abs(player.pos.y - py) <= 0.01
            and gs.grid_walls[py][px] in POWERUPS
        ):
            apply_powerup(player, gs.grid_walls[py][px])
            gs.grid_walls[py][px] = Wall.EMPTY

    if someone_died:
        alive_ids = [p.id for p in gs.players if p.alive]
        if len(alive_ids) <= 1:
            gs.game_over = True
            gs.winner_id = alive_ids[0] if len(alive_ids) == 1 else None


def update_gamestate(gs: Gamestate) -> None:
    actions_by_player: dict[int, list[Action]] = {}
    for player in gs.players:
        if player.alive:
            actions_by_player[player.id] = player.controller.get_actions(gs, player.id)

    apply_tick(gs, actions_by_player)


def clone(gs: Gamestate) -> Gamestate:
    cloned_players: list[Player] = []

    for p in gs.players:
        cpy = Player()
        cpy.id = p.id
        cpy.pos = p.pos
        cpy.facing = p.facing
        cpy.alive = p.alive
        cpy.speed = p.speed
        cpy.bomb_capacity = p.bomb_capacity
        cpy.active_bombs = p.active_bombs
        cpy.blast_radius = p.blast_radius
        cpy.speed_powerups = p.speed_powerups
        cpy.controller = p.controller
        cloned_players.append(cpy)

    cloned_bombs: list[Bomb] = [
        Bomb(
            id=b.id,
            owner_id=b.owner_id,
            pos=b.pos,
            fuse_ticks=b.fuse_ticks,
            blast_radius=b.blast_radius,
        )
        for b in gs.bombs
    ]

    return Gamestate(
        width=gs.width,
        height=gs.height,
        grid_walls=[row[:] for row in gs.grid_walls],
        flames_grid=[row[:] for row in gs.flames_grid],
        current_tick=gs.current_tick,
        bombs=cloned_bombs,
        players=cloned_players,
        game_over=gs.game_over,
        winner_id=gs.winner_id,
        powerup_drop_rate=gs.powerup_drop_rate,
        sudden_death=gs.sudden_death,
        sudden_death_index=gs.sudden_death_index,
        sudden_death_next_tick=gs.sudden_death_next_tick,
        sudden_death_ring=gs.sudden_death_ring,
    )
