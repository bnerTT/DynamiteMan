from core.vos.gamestate import Gamestate
from core.vos.position import Position


def intersects(a: Position, b: Position) -> bool:
    # Quando a diferenca entre as posicoes eh menor que 1, considerando que toda
    # entidade ocupa 1 de espaco no grid, entao, elas intersectam.
    return (abs(a.x - b.x) < 1) and (abs(a.y - b.y) < 1)


def is_inside_map(gs: Gamestate, p: Position) -> bool:
    return 0 <= p.x < gs.width and 0 <= p.y < gs.height
