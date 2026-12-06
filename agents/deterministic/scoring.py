from collections import deque
from dataclasses import dataclass
from typing import Callable

from agents.utils import Cell, WorldTimeline, neighbors, player_cell
from core.commands.gamerules import is_walkable
from core.entities.player import Player
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall

CARDINAL_DIRS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
)


@dataclass(frozen=True)
class SurviveWeights:
    """Pesos e parâmetros configuráveis do modo SURVIVE (covarde/defensivo).

    Quanto maior a pontuação final, melhor a célula como destino defensivo.
    """

    max_distance: int | None = 4       # Horizonte local: só avalia abrigos até N passos de distância
    enemy_distance: float = 3.0        # Bônus por cada célula de distância do inimigo mais próximo
    enemy_distance_cap: int = 6        # Teto para não incentivar o agente a se trancar em cantos
    free_neighbor: float = 4.0         # Bônus por cada saída livre (mobilidade)
    dead_end_penalty: float = 8.0      # Penalidade extra se a célula tiver <= 1 saída
    enemy_line_penalty: float = 3.0    # Penalidade por ficar na mesma linha/coluna de um inimigo
    bomb_line_penalty: float = 4.0     # Penalidade por ficar na mesma linha/coluna de uma bomba
    travel_cost: float = 0.8           # Custo por passo para chegar lá (prefere abrigos próximos)
    stay_bonus: float = 1.5            # Histerese leve para permanecer na célula atual
    target_hysteresis_bonus: float = 2.0  # Bônus para manter o alvo anterior e evitar ping-pong


@dataclass(frozen=True)
class BreakBoxesWeights:
    """Pesos e parâmetros configuráveis do modo BREAK_BOXES.

    Quanto maior a pontuação final, melhor o ponto para quebrar caixas.
    """

    max_distance: int | None = None    # Raio máximo de busca por caixas (None = mapa inteiro)
    box_hit: float = 10.0              # Bônus por cada caixa atingida pelo blast da bomba
    travel_cost: float = 2.0           # Custo por passo até a célula alvo
    free_neighbor: float = 1.5         # Preferência por pontos com boas rotas de fuga
    enemy_too_close_penalty: float = 6.0  # Penalidade se houver inimigo muito perto do ponto
    enemy_safe_distance: int = 2       # Distância mínima considerada "confortável" de um inimigo
    target_hysteresis_bonus: float = 2.0  # Bônus para manter a caixa alvo anterior


@dataclass(frozen=True)
class CollectWeights:
    """Pesos e parâmetros configuráveis do modo COLLECT (busca de power-ups).

    Quanto maior a pontuação final, maior a prioridade do power-up como destino.
    """

    max_distance: int | None = None    # Raio máximo de busca por power-ups (None = mapa inteiro)
    base_reward: float = 20.0          # Recompensa base de coletar um power-up
    travel_cost: float = 2.0           # Custo por passo até o power-up
    free_neighbor: float = 1.0         # Preferência por power-ups em áreas abertas
    enemy_closer_penalty: float = 10.0  # Penalidade se um inimigo estiver mais perto do item
    target_hysteresis_bonus: float = 2.5  # Bônus para manter o power-up alvo anterior


@dataclass(frozen=True)
class PathPenaltyWeights:
    """Penalidades (sempre >= 0) somadas ao custo `g` de cada passo do A* temporal.

    Valores estão na mesma escala de ticks (com speed=1, 1 passo = 10 ticks).
    """

    enemy_adjacent: float = 25.0       # Passar colado (distância <= 1) em um inimigo
    enemy_near: float = 10.0           # Passar perto (distância == 2) de um inimigo
    future_danger: float = 15.0        # Passar por célula que terá explosão em algum tick futuro
    dead_end: float = 6.0              # Entrar em célula com <= 1 saída livre


# ---------------------------------------------------------------------------
# Helpers básicos de geometria e mapa
# ---------------------------------------------------------------------------


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def nearest_enemy_distance(cell: Cell, enemies: list[Player]) -> int:
    """Distância de Manhattan até o inimigo vivo mais próximo (0 se não houver inimigos)."""
    if not enemies:
        return 0
    return min(manhattan(cell, player_cell(enemy)) for enemy in enemies)


def is_aligned_with_any(cell: Cell, targets: list[Cell]) -> bool:
    """True se `cell` compartilha linha (`y`) ou coluna (`x`) com algum alvo."""
    cx, cy = cell
    return any(cx == tx or cy == ty for tx, ty in targets)


def _virtual_player_at(player: Player, cell: Cell) -> Player:
    vp = Player()
    vp.id = player.id
    vp.pos = Position(float(cell[0]), float(cell[1]))
    vp.speed = player.speed
    vp.alive = True
    return vp


def count_free_neighbors(gs: Gamestate, cell: Cell, player: Player) -> int:
    """Conta quantos vizinhos cardeais de `cell` são atualmente caminháveis."""
    vp = _virtual_player_at(player, cell)
    return sum(
        1
        for nx, ny in neighbors(gs, cell)
        if is_walkable(gs, nx, ny, vp)
    )


def count_boxes_hit_by_bomb(
    gs: Gamestate,
    bomb_cell: Cell,
    blast_radius: int = 2,
) -> int:
    """Conta quantas `Wall.BOX` seriam destruídas por uma bomba em `bomb_cell`.

    Segue exatamente a regra do motor: `CONCRETE` interrompe o raio, e `BOX`
    é destruída mas bloqueia o restante da chama naquela direção.
    """
    bx, by = bomb_cell
    hits = 0

    for dx, dy in CARDINAL_DIRS:
        for dist in range(1, blast_radius + 1):
            fx = bx + dx * dist
            fy = by + dy * dist
            if not (0 <= fx < gs.width and 0 <= fy < gs.height):
                break

            wall = gs.grid_walls[fy][fx]
            if wall == Wall.CONCRETE:
                break
            if wall == Wall.BOX:
                hits += 1
                break

    return hits


def reachable_cells(
    gs: Gamestate,
    player: Player,
    max_distance: int | None = None,
) -> dict[Cell, int]:
    """BFS rápido retornando `{celula: distancia_em_passos}` até `max_distance` passos."""
    origin = player_cell(player)
    distances: dict[Cell, int] = {origin: 0}
    queue: deque[Cell] = deque([origin])

    while queue:
        curr = queue.popleft()
        curr_dist = distances[curr]
        if max_distance is not None and curr_dist >= max_distance:
            continue

        vp = _virtual_player_at(player, curr)
        for nxt in neighbors(gs, curr):
            if nxt in distances:
                continue
            if is_walkable(gs, nxt[0], nxt[1], vp):
                distances[nxt] = curr_dist + 1
                queue.append(nxt)

    return distances


# ---------------------------------------------------------------------------
# Funções de pontuação de células (destino)
# ---------------------------------------------------------------------------


def score_survive_cell(
    gs: Gamestate,
    player: Player,
    cell: Cell,
    enemies: list[Player],
    distance: int,
    weights: SurviveWeights = SurviveWeights(),
    is_current_target: bool = False,
) -> float:
    """Calcula quão boa é `cell` como abrigo defensivo no modo SURVIVE."""
    enemy_cells = [player_cell(e) for e in enemies]
    bomb_cells = [b.pos.grid() for b in gs.bombs]

    enemy_dist = min(nearest_enemy_distance(cell, enemies), weights.enemy_distance_cap)
    free_exits = count_free_neighbors(gs, cell, player)

    score = 0.0
    score += enemy_dist * weights.enemy_distance
    score += free_exits * weights.free_neighbor
    score -= distance * weights.travel_cost

    if free_exits <= 1:
        score -= weights.dead_end_penalty
    if is_aligned_with_any(cell, enemy_cells):
        score -= weights.enemy_line_penalty
    if is_aligned_with_any(cell, bomb_cells):
        score -= weights.bomb_line_penalty
    if distance == 0:
        score += weights.stay_bonus
    if is_current_target:
        score += weights.target_hysteresis_bonus

    return score


def score_box_target_cell(
    gs: Gamestate,
    player: Player,
    cell: Cell,
    enemies: list[Player],
    distance: int,
    blast_radius: int = 2,
    weights: BreakBoxesWeights = BreakBoxesWeights(),
    is_current_target: bool = False,
) -> float:
    """Calcula quão boa é `cell` como ponto para plantar bomba no modo BREAK_BOXES."""
    boxes_hit = count_boxes_hit_by_bomb(gs, cell, blast_radius=blast_radius)
    if boxes_hit == 0:
        return float("-inf")

    free_exits = count_free_neighbors(gs, cell, player)
    enemy_dist = nearest_enemy_distance(cell, enemies)

    score = 0.0
    score += boxes_hit * weights.box_hit
    score += free_exits * weights.free_neighbor
    score -= distance * weights.travel_cost

    if enemies and enemy_dist <= weights.enemy_safe_distance:
        score -= weights.enemy_too_close_penalty
    if is_current_target:
        score += weights.target_hysteresis_bonus

    return score


def score_collect_cell(
    gs: Gamestate,
    player: Player,
    cell: Cell,
    enemies: list[Player],
    distance: int,
    weights: CollectWeights = CollectWeights(),
    is_current_target: bool = False,
) -> float:
    """Calcula quão vantajoso é coletar o power-up localizado em `cell`."""
    free_exits = count_free_neighbors(gs, cell, player)
    enemy_dist = nearest_enemy_distance(cell, enemies)

    score = weights.base_reward
    score += free_exits * weights.free_neighbor
    score -= distance * weights.travel_cost

    if enemies and enemy_dist < distance:
        score -= weights.enemy_closer_penalty
    if is_current_target:
        score += weights.target_hysteresis_bonus

    return score


# ---------------------------------------------------------------------------
# Penalidade de travessia para o A* temporal
# ---------------------------------------------------------------------------


def make_path_penalty_fn(
    gs: Gamestate,
    timeline: WorldTimeline,
    player: Player,
    enemies: list[Player],
    weights: PathPenaltyWeights = PathPenaltyWeights(),
) -> Callable[[Cell, int], float]:
    """Cria uma `step_penalty_fn(cell, tick)` não-negativa para guiar o A* temporal.

    O A* usa essa penalidade no custo `g` para evitar rotas perigosas (coladas
    em inimigos, zonas que vão explodir em breve ou becos sem saída) sempre que
    existir um desvio mais seguro.
    """
    enemy_cells = [player_cell(e) for e in enemies]

    def step_penalty(cell: Cell, tick: int) -> float:
        penalty = 0.0

        if enemy_cells:
            dist = min(manhattan(cell, ec) for ec in enemy_cells)
            if dist <= 1:
                penalty += weights.enemy_adjacent
            elif dist == 2:
                penalty += weights.enemy_near

        if timeline.is_cell_ever_in_danger(cell, from_tick=tick):
            penalty += weights.future_danger

        if count_free_neighbors(gs, cell, player) <= 1:
            penalty += weights.dead_end

        return penalty

    return step_penalty
