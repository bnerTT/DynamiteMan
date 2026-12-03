import unittest

from agents.utils import (
    get_enemies,
    get_player,
    is_centered,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.tests.tests import make_player
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall


class TestAgentUtils(unittest.TestCase):
    def setUp(self) -> None:
        self.p1 = make_player(1, 0.0, 0.0)
        self.p2 = make_player(2, 2.0, 0.0)
        self.p2.speed = 2
        self.p3 = make_player(3, 2.0, 2.0)
        self.p3.alive = False

        self.gs = Gamestate(
            width=3,
            height=3,
            grid_walls=[[Wall.EMPTY] * 3 for _ in range(3)],
            flames_grid=[[-1] * 3 for _ in range(3)],
            players=[self.p1, self.p2, self.p3],
        )

    def test_get_player(self) -> None:
        self.assertIs(get_player(self.gs, 1), self.p1)
        self.assertIs(get_player(self.gs, 2), self.p2)
        with self.assertRaises(ValueError):
            get_player(self.gs, 99)

    def test_get_enemies(self) -> None:
        # Para p1, apenas p2 é inimigo vivo (p3 está morto)
        enemies = get_enemies(self.gs, 1)
        self.assertEqual([e.id for e in enemies], [2])

    def test_player_cell(self) -> None:
        self.p1.pos = Position(1.2, 2.8)
        self.assertEqual(player_cell(self.p1), (1, 3))

    def test_is_centered(self) -> None:
        self.p1.pos = Position(1.0, 2.0)
        self.assertTrue(is_centered(self.p1))

        # Pequena imprecisão de float ainda conta como centralizado
        self.p1.pos = Position(1.0000001, 2.0)
        self.assertTrue(is_centered(self.p1))

        # No meio entre dois blocos não está centralizado
        self.p1.pos = Position(1.5, 2.0)
        self.assertFalse(is_centered(self.p1))

    def test_neighbors(self) -> None:
        # Canto (0, 0) só tem 2 vizinhos dentro do mapa
        self.assertEqual(set(neighbors(self.gs, (0, 0))), {(1, 0), (0, 1)})
        # Centro (1, 1) tem os 4 vizinhos
        self.assertEqual(
            set(neighbors(self.gs, (1, 1))),
            {(1, 0), (1, 2), (0, 1), (2, 1)},
        )

    def test_ticks_per_cell(self) -> None:
        self.assertEqual(ticks_per_cell(self.p1), 10)  # speed=1 -> 0.1/tick -> 10 ticks
        self.assertEqual(ticks_per_cell(self.p2), 5)   # speed=2 -> 0.2/tick -> 5 ticks