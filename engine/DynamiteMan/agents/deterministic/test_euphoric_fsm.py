import unittest

from agents.deterministic import AgentMode, DeterministicAgent
from core.commands.gamerules import BASE_SPEED, update_gamestate
from core.commands.mapgen import generate_random_map
from agents.deterministic.personalities import BotPersonality
from core.entities.bomb import Bomb
from core.tests.tests import make_player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall


class TestEuphoricFSM(unittest.TestCase):
    def make_state(self, origin=(1, 1), enemies=((2, 1),), width=5, height=5, grid=None):
        agent = DeterministicAgent(config={"fsm": {"enable_attack": True, "enable_collect": False}})
        player = make_player(1, *origin)
        player.controller = agent
        gs = Gamestate(
            width=width,
            height=height,
            grid_walls=grid if grid is not None else [[Wall.EMPTY] * width for _ in range(height)],
            flames_grid=[[-1] * width for _ in range(height)],
            players=[player] + [make_player(i, *pos) for i, pos in enumerate(enemies, 2)],
        )
        return agent, gs, player

    def test_attack_chooses_nearest_reachable_enemy(self):
        agent, gs, _ = self.make_state(origin=(1, 2), enemies=((4, 2), (4, 4)))
        self.assertEqual(agent.get_actions(gs, 1), [Action.RIGHT])
        self.assertEqual(agent.mode, AgentMode.ATTACK)
        self.assertEqual(agent.current_target, (2, 2))

    def test_adjacent_enemy_does_not_trigger_coward_mode(self):
        agent, gs, _ = self.make_state()
        self.assertEqual(agent.get_actions(gs, 1), [Action.BOMB])
        self.assertEqual(agent.mode, AgentMode.ATTACK)
        self.assertEqual(gs.bombs, [])  # A simulação não altera o estado real.

    def test_attack_transitions_to_survive_and_survives_own_bomb(self):
        agent, gs, player = self.make_state()
        update_gamestate(gs)
        self.assertEqual(agent.mode, AgentMode.ATTACK)
        self.assertEqual(len(gs.bombs), 1)
        update_gamestate(gs)
        self.assertEqual(agent.mode, AgentMode.SURVIVE)
        for _ in range(155):
            if gs.game_over:
                break
            update_gamestate(gs)
        self.assertTrue(player.alive)
        self.assertEqual(len(gs.bombs), 0)

    def test_foreign_bomb_has_priority_over_attack(self):
        agent, gs, _ = self.make_state()
        gs.bombs.append(Bomb(id=1, owner_id=2, pos=Position(1, 1), fuse_ticks=50, blast_radius=2))
        actions = agent.get_actions(gs, 1)
        self.assertEqual(agent.mode, AgentMode.SURVIVE)
        self.assertNotIn(Action.BOMB, actions)

    def test_no_bomb_when_escape_is_impossible(self):
        agent, gs, _ = self.make_state(origin=(1, 0), enemies=((2, 0),), width=3, height=1)
        self.assertEqual(agent.get_actions(gs, 1), [Action.IDLE])
        self.assertEqual(agent.mode, AgentMode.SURVIVE)

    def test_inaccessible_enemy_falls_back_to_break_boxes(self):
        grid = [[Wall.EMPTY, Wall.EMPTY, Wall.BOX, Wall.EMPTY],
                [Wall.EMPTY, Wall.EMPTY, Wall.CONCRETE, Wall.EMPTY],
                [Wall.EMPTY, Wall.EMPTY, Wall.CONCRETE, Wall.EMPTY]]
        agent, gs, _ = self.make_state(origin=(0, 0), enemies=((3, 0),), width=4, height=3, grid=grid)
        agent.get_actions(gs, 1)
        self.assertEqual(agent.mode, AgentMode.BREAK_BOXES)

    def test_attack_uses_real_blast_radius(self):
        agent, gs, _ = self.make_state(origin=(1, 2), enemies=((3, 2),))
        self.assertEqual(agent.get_actions(gs, 1), [Action.BOMB])
        self.assertEqual(agent.mode, AgentMode.ATTACK)

    def test_attack_repositions_when_nearest_bomb_is_unsafe(self):
        grid = [[Wall.EMPTY, Wall.EMPTY, Wall.CONCRETE],
                [Wall.EMPTY, Wall.CONCRETE, Wall.CONCRETE],
                [Wall.CONCRETE, Wall.CONCRETE, Wall.CONCRETE]]
        agent, gs, player = self.make_state(origin=(0, 0), enemies=((1, 0),), width=3, height=3, grid=grid)
        self.assertIn(agent.get_actions(gs, 1)[0], (Action.RIGHT, Action.DOWN))
        self.assertEqual(agent.mode, AgentMode.ATTACK)
        self.assertNotEqual(agent.current_target, (0, 0))

    def test_attack_when_players_overlap(self):
        agent, gs, _ = self.make_state(origin=(2, 2), enemies=((2, 2),))
        self.assertEqual(agent.get_actions(gs, 1), [Action.BOMB])

    def test_procedural_map_bots_do_not_stall_at_spawn(self):
        for seed in (0, 1, 2, 3):
            with self.subTest(seed=seed):
                players = [make_player(i, *pos) for i, pos in enumerate(
                    ((0, 0), (8, 0), (0, 8), (8, 8)), 1)]
                for player in players:
                    player.speed = BASE_SPEED
                    if player.id != 1:
                        player.controller = DeterministicAgent(personality=BotPersonality.EUPHORIC)
                gs = Gamestate(width=9, height=9,
                    grid_walls=generate_random_map(9, 9, 0.6, seed),
                    flames_grid=[[-1]*9 for _ in range(9)], players=players)
                planted = set()
                for _ in range(360):
                    update_gamestate(gs)
                    planted.update(b.owner_id for b in gs.bombs)
                    if gs.game_over:
                        break
                self.assertEqual(planted, {2, 3, 4})

    def test_attack_disabled_preserves_original_close_enemy_rule(self):
        agent, gs, _ = self.make_state()
        agent.update_config({"fsm": {"enable_attack": False}})
        agent.get_actions(gs, 1)
        self.assertEqual(agent.mode, AgentMode.SURVIVE)

    def test_no_available_bomb_falls_back_to_survive(self):
        agent, gs, player = self.make_state()
        player.active_bombs = player.bomb_capacity
        self.assertNotIn(Action.BOMB, agent.get_actions(gs, 1))
        self.assertEqual(agent.mode, AgentMode.SURVIVE)

    def test_attack_resumes_after_danger_passes(self):
        agent, gs, _ = self.make_state()
        gs.bombs.append(Bomb(id=1, owner_id=2, pos=Position(1, 1), fuse_ticks=50, blast_radius=2))
        agent.get_actions(gs, 1)
        self.assertEqual(agent.mode, AgentMode.SURVIVE)
        gs.bombs.clear()
        self.assertEqual(agent.get_actions(gs, 1), [Action.BOMB])
        self.assertEqual(agent.mode, AgentMode.ATTACK)


if __name__ == "__main__":
    unittest.main()
