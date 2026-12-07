import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from agents.qlearning.rl_utils import (
    DEFAULT_REWARD_PROFILE,
    REWARD_PROFILES,
    compute_reward,
    get_reward_profile,
)
from core.tests.tests import make_player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.walls import Wall


def _empty_gs(p1_x: float = 1.0, p2_x: float = 3.0) -> Gamestate:
    return Gamestate(
        width=5,
        height=3,
        grid_walls=[[Wall.EMPTY] * 5 for _ in range(3)],
        flames_grid=[[-1] * 5 for _ in range(3)],
        players=[make_player(1, p1_x, 1.0), make_player(2, p2_x, 1.0)],
    )


class TestRewardProfiles(unittest.TestCase):
    def test_todos_os_perfis_possuem_mesmas_chaves_e_sem_reward_hacking(self) -> None:
        base_keys = set(REWARD_PROFILES[DEFAULT_REWARD_PROFILE].keys())
        self.assertEqual(
            set(REWARD_PROFILES.keys()),
            {"padrao", "assassino", "pacifista", "minerador", "estrategista", "pirotecnico"},
        )

        for name, weights in REWARD_PROFILES.items():
            self.assertEqual(set(weights.keys()), base_keys, f"Chaves inválidas em {name}")
            self.assertLess(
                weights["approach_enemy"] + weights["retreat_enemy"],
                0.0,
                f"Oscilação de distância positiva em {name}",
            )
            self.assertLess(
                weights["escape_danger"] + weights["enter_danger"],
                0.0,
                f"Loop de perigo positivo em {name}",
            )
            if name != "padrao":
                self.assertLess(
                    weights["voronoi_escape_corner"] + weights["voronoi_cornered"],
                    0.0,
                    f"Loop de cerco Voronoi positivo em {name}",
                )

    def test_assassino_vs_pacifista_em_ataque_e_fuga(self) -> None:
        # P1 se aproximou do inimigo (dist 3 -> 2) e plantou bomba alinhada
        gs_close = _empty_gs(p1_x=1.0, p2_x=3.0)
        r_padrao = compute_reward(
            prev_in_danger=False,
            prev_boxes=0,
            prev_enemies=1,
            prev_enemy_dist=3,
            prev_enemy_in_blast=True,
            prev_near_box=False,
            chosen_action=Action.BOMB,
            gs=gs_close,
            player_id=1,
            use_voronoi=False,
            reward_profile="padrao",
        )
        r_assassino = compute_reward(
            prev_in_danger=False,
            prev_boxes=0,
            prev_enemies=1,
            prev_enemy_dist=3,
            prev_enemy_in_blast=True,
            prev_near_box=False,
            chosen_action=Action.BOMB,
            gs=gs_close,
            player_id=1,
            use_voronoi=False,
            reward_profile="assassino",
        )
        r_pacifista = compute_reward(
            prev_in_danger=False,
            prev_boxes=0,
            prev_enemies=1,
            prev_enemy_dist=3,
            prev_enemy_in_blast=True,
            prev_near_box=False,
            chosen_action=Action.BOMB,
            gs=gs_close,
            player_id=1,
            use_voronoi=False,
            reward_profile="pacifista",
        )
        self.assertGreater(r_assassino, r_padrao)
        self.assertLess(r_pacifista, 0.0)

        # P1 recuou do inimigo (dist 2 -> 3): pacifista ganha, assassino perde
        gs_far = _empty_gs(p1_x=0.0, p2_x=3.0)
        r_pac_retreat = compute_reward(
            prev_in_danger=False,
            prev_boxes=0,
            prev_enemies=1,
            prev_enemy_dist=2,
            prev_enemy_in_blast=False,
            prev_near_box=False,
            chosen_action=Action.LEFT,
            gs=gs_far,
            player_id=1,
            use_voronoi=False,
            reward_profile="pacifista",
        )
        r_ass_retreat = compute_reward(
            prev_in_danger=False,
            prev_boxes=0,
            prev_enemies=1,
            prev_enemy_dist=2,
            prev_enemy_in_blast=False,
            prev_near_box=False,
            chosen_action=Action.LEFT,
            gs=gs_far,
            player_id=1,
            use_voronoi=False,
            reward_profile="assassino",
        )
        self.assertGreater(r_pac_retreat, 0.0)
        self.assertLess(r_ass_retreat, 0.0)

    def test_get_reward_profile_override_e_erro(self) -> None:
        custom = get_reward_profile({"win": 999.0})
        self.assertEqual(custom["win"], 999.0)
        self.assertEqual(custom["death"], REWARD_PROFILES["padrao"]["death"])

        with self.assertRaises(ValueError):
            get_reward_profile("inexistente")


if __name__ == "__main__":
    unittest.main(verbosity=2)
