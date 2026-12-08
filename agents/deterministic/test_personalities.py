import unittest

import pygame
from agents.deterministic.agent import AgentMode, DeterministicAgent
from agents.deterministic.personalities import BotPersonality, personality_config
from core.tests.tests import make_player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.walls import Wall
from main import (BOT_SELECTION_KEYS, DETERMINISTIC_PRESETS, _apply_personality,
                  _current_personalities, gen_gamestate)


class TestBotPersonalities(unittest.TestCase):
    def test_profiles_do_not_inherit_previous_weights(self):
        agent = DeterministicAgent(personality=BotPersonality.COWARD)
        for profile in (BotPersonality.EUPHORIC, BotPersonality.BOX_BREAKER,
                        BotPersonality.BALANCED, BotPersonality.COWARD):
            agent.set_personality(profile)
            fresh = DeterministicAgent(personality=profile)
            for attr in ('fsm', 'survive_weights', 'break_boxes_weights',
                         'collect_weights', 'path_weights'):
                self.assertEqual(getattr(agent, attr), getattr(fresh, attr))

    def test_configs_are_independent(self):
        config = personality_config(BotPersonality.EUPHORIC)
        config['fsm']['enable_attack'] = False
        self.assertTrue(personality_config(BotPersonality.EUPHORIC)['fsm']['enable_attack'])

    def test_euphoric_personality_executes_attack(self):
        player = make_player(1, 1, 1)
        agent = DeterministicAgent(personality=BotPersonality.EUPHORIC)
        player.controller = agent
        gs = Gamestate(width=5, height=5, grid_walls=[[Wall.EMPTY]*5 for _ in range(5)],
                       flames_grid=[[-1]*5 for _ in range(5)],
                       players=[player, make_player(2, 2, 1)])
        self.assertEqual(agent.get_actions(gs, 1), [Action.BOMB])
        self.assertEqual(agent.mode, AgentMode.ATTACK)
        self.assertFalse(agent.fsm.enable_collect)
        self.assertFalse(gs.bombs)
        agent.set_personality(BotPersonality.BALANCED)
        self.assertNotIn(Action.BOMB, agent.get_actions(gs, 1))
        self.assertEqual(agent.mode, AgentMode.SURVIVE)

    def test_switch_preserves_current_movement(self):
        agent = DeterministicAgent(personality=BotPersonality.BALANCED)
        agent.current_action = Action.RIGHT
        agent.current_target = (2, 1)
        agent._attack_path = [(1, 1), (2, 1)]
        agent.set_personality(BotPersonality.EUPHORIC)
        self.assertEqual(agent.current_action, Action.RIGHT)
        self.assertIsNone(agent.current_target)
        self.assertIsNone(agent._attack_path)

    def test_default_game_starts_with_euphoric_deterministic_bot(self):
        self.assertEqual(_current_personalities(gen_gamestate()),
                         {3: BotPersonality.EUPHORIC})

    def test_individual_selection_and_restart(self):
        # Test restart preservation through gen_gamestate for the default lineup
        gs = gen_gamestate({3: BotPersonality.BALANCED})
        p1_ctrl = gs.players[0].controller
        _apply_personality(gs, DETERMINISTIC_PRESETS[pygame.K_4],
                           BOT_SELECTION_KEYS[pygame.K_F3])
        self.assertEqual(_current_personalities(gs), {3: BotPersonality.EUPHORIC})
        self.assertIs(gs.players[0].controller, p1_ctrl)
        self.assertEqual(_current_personalities(gen_gamestate(_current_personalities(gs))),
                         {3: BotPersonality.EUPHORIC})

        # Test individual vs broadcast selection across multiple deterministic bots
        players = [make_player(1, 0, 0)]
        for pid, pos, prof in (
            (2, (4, 0), BotPersonality.COWARD),
            (3, (0, 4), BotPersonality.BALANCED),
            (4, (4, 4), BotPersonality.BALANCED),
        ):
            p = make_player(pid, *pos)
            p.controller = DeterministicAgent(personality=prof)
            players.append(p)
        multi_gs = Gamestate(
            width=5,
            height=5,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(5)],
            flames_grid=[[-1] * 5 for _ in range(5)],
            players=players,
        )
        non_det = multi_gs.players[0].controller
        _apply_personality(multi_gs, DETERMINISTIC_PRESETS[pygame.K_4],
                           BOT_SELECTION_KEYS[pygame.K_F3])
        self.assertEqual(
            _current_personalities(multi_gs),
            {2: BotPersonality.COWARD, 3: BotPersonality.EUPHORIC, 4: BotPersonality.BALANCED},
        )
        self.assertIs(multi_gs.players[0].controller, non_det)
        _apply_personality(multi_gs, BotPersonality.EUPHORIC, BOT_SELECTION_KEYS[pygame.K_F1])
        self.assertEqual(
            _current_personalities(multi_gs),
            dict.fromkeys((2, 3, 4), BotPersonality.EUPHORIC),
        )
        self.assertIs(multi_gs.players[0].controller, non_det)


if __name__ == '__main__':
    unittest.main()
