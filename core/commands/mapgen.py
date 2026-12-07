from functools import lru_cache
import random

from core.vos.walls import Wall


def corner_spawn_safe_cells(width: int, height: int) -> set[tuple[int, int]]:
    """Retorna os 4 cantos e seus 2 vizinhos adjacentes (L de spawn seguro)."""
    safe: set[tuple[int, int]] = set()
    corners = [
        (0, 0, 1, 1),
        (width - 1, 0, -1, 1),
        (0, height - 1, 1, -1),
        (width - 1, height - 1, -1, -1),
    ]
    for cx, cy, dx, dy in corners:
        safe.add((cx, cy))
        if 0 <= cx + dx < width:
            safe.add((cx + dx, cy))
        if 0 <= cy + dy < height:
            safe.add((cx, cy + dy))
    return safe


def generate_random_map(
    width: int = 9,
    height: int = 9,
    box_density: float = 0.6,
    seed: int | None = None,
) -> list[list[Wall]]:
    """Gera um mapa estilo Bomberman randomizado com spawn seguro nos 4 cantos.

    - Pilares fixos de `Wall.CONCRETE` nas coordenadas ímpares `(x % 2 == 1 and y % 2 == 1)`.
    - Os 4 cantos e ao menos 1 célula adjacente em cada direção ficam sempre `Wall.EMPTY`.
    - Demais células recebem `Wall.BOX` com probabilidade `box_density`.
    """
    rng = random.Random(seed)
    safe_spawns = corner_spawn_safe_cells(width, height)
    grid: list[list[Wall]] = []

    for y in range(height):
        row: list[Wall] = []
        for x in range(width):
            if x % 2 == 1 and y % 2 == 1:
                row.append(Wall.CONCRETE)
            elif (x, y) in safe_spawns:
                row.append(Wall.EMPTY)
            elif rng.random() < box_density:
                row.append(Wall.BOX)
            else:
                row.append(Wall.EMPTY)
        grid.append(row)

    return grid


@lru_cache(maxsize=16)
def build_sudden_death_spiral(width: int, height: int) -> tuple[tuple[int, int, int], ...]:
    """Sequência espiral horária `(x, y, ring)` começando no canto superior esquerdo `(0, 0)`.

    Cada `ring` (frame) fecha 2 linhas (topo e base) e 2 colunas (esquerda e direita),
    avançando para o centro até cobrir 100% do mapa.
    """
    sequence: list[tuple[int, int, int]] = []
    top, bottom = 0, height - 1
    left, right = 0, width - 1
    ring = 0

    while left <= right and top <= bottom:
        # Linha superior: esquerda -> direita
        for x in range(left, right + 1):
            sequence.append((x, top, ring))
        # Coluna direita: cima -> baixo
        for y in range(top + 1, bottom + 1):
            sequence.append((right, y, ring))
        # Linha inferior: direita -> esquerda
        if top < bottom:
            for x in range(right - 1, left - 1, -1):
                sequence.append((x, bottom, ring))
        # Coluna esquerda: baixo -> cima
        if left < right:
            for y in range(bottom - 1, top, -1):
                sequence.append((left, y, ring))

        top += 1
        bottom -= 1
        left += 1
        right -= 1
        ring += 1

    return tuple(sequence)
