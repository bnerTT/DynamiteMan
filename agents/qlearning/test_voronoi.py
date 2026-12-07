import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from agents.qlearning.voronoi import (
    best_territory_action,
    compute_voronoi,
    is_cornered,
    voronoi_traps_enemy,
)
from core.entities.bomb import Bomb
from core.tests.tests import make_player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall


class TestVoronoi(unittest.TestCase):
    def test_mapa_simetrico_divide_territorio_e_fronteira(self) -> None:
        # Corredor 5x1: P1 em (0,0) e P2 em (4,0) -> (0,0),(1,0) de P1; (2,0) fronteira; (3,0),(4,0) de P2
        p1 = make_player(1, 0.0, 0.0)
        p2 = make_player(2, 4.0, 0.0)
        gs = Gamestate(
            width=5,
            height=1,
            grid_walls=[[Wall.EMPTY] * 5],
            flames_grid=[[-1] * 5],
            players=[p1, p2],
        )

        v = compute_voronoi(gs)
        self.assertEqual(v.areas[1], 2)
        self.assertEqual(v.areas[2], 2)
        self.assertEqual(v.owners[(2, 0)], 0)
        self.assertEqual(v.contested, 1)

    def test_detecta_encurralamento_por_bomba_ou_inimigo(self) -> None:
        # P1 preso no canto esquerdo de um corredor 6x1 por uma bomba em (2,0)
        p1 = make_player(1, 0.0, 0.0)
        p2 = make_player(2, 5.0, 0.0)
        gs = Gamestate(
            width=6,
            height=1,
            grid_walls=[[Wall.EMPTY] * 6],
            flames_grid=[[-1] * 6],
            bombs=[Bomb(id=1, owner_id=2, pos=Position(2, 0), fuse_ticks=80, blast_radius=2)],
            players=[p1, p2],
        )

        v = compute_voronoi(gs)
        self.assertEqual(v.areas[1], 2)  # Só (0,0) e (1,0)
        self.assertTrue(is_cornered(v, 1, threshold=5))

    def test_best_territory_action_foge_do_canto_para_espaco_aberto(self) -> None:
        # Mapa 5x3: P1 encurralado no canto (0,0) com P2 em (2,1).
        # Sair do canto (RIGHT para (1,0) ou DOWN para (0,1)) expande o território Voronoi.
        p1 = make_player(1, 0.0, 0.0)
        p2 = make_player(2, 2.0, 1.0)
        gs = Gamestate(
            width=5,
            height=3,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(3)],
            flames_grid=[[-1] * 5 for _ in range(3)],
            players=[p1, p2],
        )

        act = best_territory_action(gs, 1, [Action.RIGHT, Action.DOWN])
        self.assertIn(act, (Action.RIGHT, Action.DOWN))

    def test_voronoi_traps_enemy_detecta_fechamento_de_corredor(self) -> None:
        # Corredor 6x1: P2 em (0,0), P1 em (2,0). Se P1 plantar em (2,0), P2 fica preso em 2 células!
        p1 = make_player(1, 2.0, 0.0)
        p2 = make_player(2, 0.0, 0.0)
        gs = Gamestate(
            width=6,
            height=1,
            grid_walls=[[Wall.EMPTY] * 6],
            flames_grid=[[-1] * 6],
            players=[p1, p2],
        )

        self.assertTrue(voronoi_traps_enemy(gs, 1, trap_threshold=2))

    def test_powerup_nao_bloqueia_expansao_voronoi(self) -> None:
        # Power-up no meio do corredor 5x1 deve ser atravessável pelo Voronoi
        p1 = make_player(1, 0.0, 0.0)
        p2 = make_player(2, 4.0, 0.0)
        gs = Gamestate(
            width=5,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.POWERUP_BOMB_UP, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1] * 5],
            players=[p1, p2],
        )

        v = compute_voronoi(gs)
        self.assertEqual(v.areas[1], 2)
        self.assertEqual(v.owners[(1, 0)], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
