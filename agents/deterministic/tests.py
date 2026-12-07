import unittest

from agents.deterministic import (
    AgentMode,
    DeterministicAgent,
    SurviveWeights,
    break_boxes_action,
    count_boxes_hit_by_bomb,
    count_free_neighbors,
    make_path_penalty_fn,
    pick_best_box_target,
    pick_best_survive_cell,
    reachable_cells,
    score_box_target_cell,
    score_survive_cell,
    survive_action,
)
from agents.pathfinding import temporal_astar
from agents.utils import build_world_timeline
from core.commands.gamerules import update_gamestate
from core.entities.bomb import Bomb
from core.tests.tests import make_player
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall


class TestDeterministicScoring(unittest.TestCase):
    def test_count_boxes_hit_by_bomb_respects_concrete_and_box_blocking(self) -> None:
        # Linha 0: [EMPTY, BOX, BOX, EMPTY, EMPTY]
        # Linha 1: [CONCRETE, EMPTY, EMPTY, EMPTY, EMPTY]
        # Linha 2: [BOX, EMPTY, EMPTY, EMPTY, EMPTY]
        grid = [
            [Wall.EMPTY, Wall.BOX, Wall.BOX, Wall.EMPTY, Wall.EMPTY],
            [Wall.CONCRETE, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            [Wall.BOX, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=5,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 5 for _ in range(3)],
            players=[],
        )
        # Em (0, 0) com raio 2:
        # - Direita: acerta (1,0) e para (não atravessa para (2,0))
        # - Baixo: concreto em (0,1) bloqueia (0,2)
        self.assertEqual(count_boxes_hit_by_bomb(gs, (0, 0), blast_radius=2), 1)

        # Em (1, 1) com raio 2: acerta (1,0) acima; (0,1) é concreto
        self.assertEqual(count_boxes_hit_by_bomb(gs, (1, 1), blast_radius=2), 1)

    def test_score_survive_prefers_open_cell_far_from_enemy(self) -> None:
        p1 = make_player(1, 2.0, 2.0)
        enemy = make_player(2, 0.0, 0.0)
        gs = Gamestate(
            width=5,
            height=5,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(5)],
            flames_grid=[[-1] * 5 for _ in range(5)],
            players=[p1, enemy],
        )

        # (3, 3): longe do inimigo, fora do alinhamento, 4 saídas livres
        good = score_survive_cell(gs, p1, (3, 3), [enemy], distance=2)
        # (1, 0): colado e alinhado com o inimigo em (0, 0)
        bad = score_survive_cell(gs, p1, (1, 0), [enemy], distance=2)
        self.assertGreater(good, bad)

    def test_score_box_target_prefers_more_boxes_over_single_box(self) -> None:
        p1 = make_player(1, 2.0, 2.0)
        grid = [
            [Wall.EMPTY, Wall.BOX, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            [Wall.BOX, Wall.EMPTY, Wall.BOX, Wall.EMPTY, Wall.EMPTY],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.BOX],
        ]
        gs = Gamestate(
            width=5,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 5 for _ in range(3)],
            players=[p1],
        )
        # (1, 1) atinge 3 caixas ((1,0), (0,1), (2,1)); (3, 2) atinge só 1 ((4,2))
        s_three = score_box_target_cell(gs, p1, (1, 1), [], distance=2, blast_radius=2)
        s_one = score_box_target_cell(gs, p1, (3, 2), [], distance=1, blast_radius=2)
        self.assertGreater(s_three, s_one)
        self.assertEqual(count_free_neighbors(gs, (1, 1), p1), 1)


class TestWeightedAStar(unittest.TestCase):
    def test_temporal_astar_detours_around_enemy_penalty(self) -> None:
        # Mapa 5x3 aberto: jogador em (0, 0) quer ir para (4, 0)
        # Inimigo em (2, 0) torna a linha y=0 cara (adjacente ao inimigo).
        # O A* com step_penalty_fn deve desviar por baixo (y=1 ou y=2).
        p1 = make_player(1, 0.0, 0.0)
        enemy = make_player(2, 2.0, 0.0)
        gs = Gamestate(
            width=5,
            height=3,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(3)],
            flames_grid=[[-1] * 5 for _ in range(3)],
            players=[p1, enemy],
        )
        tl = build_world_timeline(gs)
        penalty_fn = make_path_penalty_fn(gs, tl, p1, [enemy])

        path = temporal_astar(
            timeline=tl,
            player=p1,
            start=(0, 0),
            goal=(4, 0),
            step_penalty_fn=penalty_fn,
        )
        self.assertIsNotNone(path)
        assert path is not None
        # Não deve passar pela célula do inimigo nem colado em (2, 1) se puder ir por y=2
        self.assertNotIn((2, 0), path)
        self.assertTrue(any(y == 2 for _, y in path))


class TestDeterministicModes(unittest.TestCase):
    def test_survive_escapes_immediate_bomb_danger(self) -> None:
        p1 = make_player(1, 0.0, 0.0)
        bomb = Bomb(id=1, owner_id=1, pos=Position(0, 0), fuse_ticks=30, blast_radius=2)
        gs = Gamestate(
            width=4,
            height=4,
            grid_walls=[[Wall.EMPTY] * 4 for _ in range(4)],
            flames_grid=[[-1] * 4 for _ in range(4)],
            bombs=[bomb],
            players=[p1],
        )
        actions = survive_action(gs, p1)
        self.assertIn(actions[0], (Action.RIGHT, Action.DOWN))

    def test_survive_moves_away_from_close_enemy_when_safe(self) -> None:
        p1 = make_player(1, 1.0, 0.0)
        enemy = make_player(2, 0.0, 0.0)
        gs = Gamestate(
            width=5,
            height=5,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(5)],
            flames_grid=[[-1] * 5 for _ in range(5)],
            players=[p1, enemy],
        )
        tl = build_world_timeline(gs)
        target = pick_best_survive_cell(gs, tl, p1, [enemy])
        self.assertIsNotNone(target)
        assert target is not None
        self.assertNotEqual(target, (1, 0))

        actions = survive_action(gs, p1, timeline=tl)
        self.assertIn(actions[0], (Action.RIGHT, Action.DOWN))

    def test_break_boxes_plants_bomb_when_at_best_target(self) -> None:
        p1 = make_player(1, 1.0, 1.0)
        grid = [
            [Wall.EMPTY, Wall.BOX, Wall.EMPTY, Wall.EMPTY],
            [Wall.BOX, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=4,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 4 for _ in range(3)],
            players=[p1],
        )
        tl = build_world_timeline(gs)
        self.assertEqual(pick_best_box_target(gs, tl, p1), (1, 1))
        self.assertEqual(break_boxes_action(gs, p1, timeline=tl), [Action.BOMB])

    def test_break_boxes_moves_toward_box_then_plants(self) -> None:
        p1 = make_player(1, 0.0, 0.0)
        grid = [
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.BOX],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=4,
            height=2,
            grid_walls=grid,
            flames_grid=[[-1] * 4 for _ in range(2)],
            players=[p1],
        )
        actions = break_boxes_action(gs, p1)
        self.assertEqual(actions, [Action.RIGHT])

    def test_max_distance_limits_survive_horizon(self) -> None:
        p1 = make_player(1, 0.0, 0.0)
        enemy = make_player(2, 0.0, 1.0)
        gs = Gamestate(
            width=7,
            height=7,
            grid_walls=[[Wall.EMPTY] * 7 for _ in range(7)],
            flames_grid=[[-1] * 7 for _ in range(7)],
            players=[p1, enemy],
        )
        tl = build_world_timeline(gs)
        local = reachable_cells(gs, p1, max_distance=2)
        self.assertTrue(all(d <= 2 for d in local.values()))

        target = pick_best_survive_cell(
            gs, tl, p1, [enemy], weights=SurviveWeights(max_distance=2)
        )
        self.assertIsNotNone(target)
        assert target is not None
        self.assertIn(target, local)

    def test_hysteresis_keeps_current_target_on_tie(self) -> None:
        # Mapa simétrico 5x1: p1 em (2,0); (1,0) e (3,0) são simétricas com 2 saídas.
        p1 = make_player(1, 2.0, 0.0)
        grid = [[Wall.EMPTY] * 5]
        gs = Gamestate(
            width=5,
            height=1,
            grid_walls=grid,
            flames_grid=[[-1] * 5],
            players=[p1],
        )
        tl = build_world_timeline(gs)
        w = SurviveWeights(max_distance=4, stay_bonus=0.0, target_hysteresis_bonus=2.0)
        self.assertEqual(
            pick_best_survive_cell(gs, tl, p1, [], weights=w, current_target=(3, 0)),
            (3, 0),
        )
        self.assertEqual(
            pick_best_survive_cell(gs, tl, p1, [], weights=w, current_target=(1, 0)),
            (1, 0),
        )


class TestDeterministicAgentFSM(unittest.TestCase):
    def test_config_dict_and_runtime_update(self) -> None:
        agent = DeterministicAgent(
            config={
                "fsm": {"coward_enemy_distance": 3},
                "survive": {"max_distance": 5, "enemy_distance": 6.0},
                "break_boxes": {"box_hit": 15.0},
                "path": {"enemy_adjacent": 40.0},
            }
        )
        self.assertEqual(agent.fsm.coward_enemy_distance, 3)
        self.assertEqual(agent.survive_weights.max_distance, 5)
        self.assertEqual(agent.survive_weights.enemy_distance, 6.0)
        self.assertEqual(agent.break_boxes_weights.box_hit, 15.0)
        self.assertEqual(agent.path_weights.enemy_adjacent, 40.0)

        agent.update_config({"survive": {"max_distance": 2}})
        self.assertEqual(agent.survive_weights.max_distance, 2)
        self.assertEqual(agent.survive_weights.enemy_distance, 6.0)

        with self.assertRaises(ValueError):
            agent.update_config({"invalid_section": {}})

    def test_fsm_switches_to_survive_when_enemy_within_coward_distance(self) -> None:
        agent = DeterministicAgent(config={"fsm": {"coward_enemy_distance": 2}})
        p1 = make_player(1, 0.0, 0.0)
        p1.controller = agent
        enemy = make_player(2, 2.0, 0.0)
        grid = [
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.BOX],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=4,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 4 for _ in range(3)],
            players=[p1, enemy],
        )
        agent.get_actions(gs, 1)
        self.assertEqual(agent.mode, AgentMode.SURVIVE)

    def test_fsm_breaks_box_and_escapes_own_bomb_alive(self) -> None:
        agent = DeterministicAgent()
        p1 = make_player(1, 0.0, 0.0)
        p1.controller = agent
        grid = [
            [Wall.EMPTY, Wall.EMPTY, Wall.BOX, Wall.EMPTY],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=4,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 4 for _ in range(3)],
            players=[p1],
        )

        saw_break_boxes = False
        saw_survive_after_bomb = False
        for _ in range(200):
            update_gamestate(gs)
            if agent.mode == AgentMode.BREAK_BOXES:
                saw_break_boxes = True
            if gs.bombs and agent.mode == AgentMode.SURVIVE:
                saw_survive_after_bomb = True

        self.assertTrue(saw_break_boxes)
        self.assertTrue(saw_survive_after_bomb)
        self.assertTrue(p1.alive)
        self.assertEqual(gs.grid_walls[0][2], Wall.EMPTY)

    def test_fsm_collects_reachable_powerup_and_ignores_blocked_one(self) -> None:
        agent = DeterministicAgent(config={"fsm": {"enable_collect": True}})
        p1 = make_player(1, 0.0, 0.0)
        p1.controller = agent
        # Power-up acessível em (2, 0); power-up isolado por concreto em (0, 2)
        grid = [
            [Wall.EMPTY, Wall.EMPTY, Wall.POWERUP_SPEED_UP, Wall.EMPTY],
            [Wall.CONCRETE, Wall.CONCRETE, Wall.EMPTY, Wall.EMPTY],
            [Wall.POWERUP_BOMB_UP, Wall.CONCRETE, Wall.EMPTY, Wall.EMPTY],
        ]
        gs = Gamestate(
            width=4,
            height=3,
            grid_walls=grid,
            flames_grid=[[-1] * 4 for _ in range(3)],
            players=[p1],
        )

        saw_collect = False
        for _ in range(40):
            update_gamestate(gs)
            if agent.mode == AgentMode.COLLECT:
                saw_collect = True

        from core.commands.gamerules import SPEED_TIERS

        self.assertTrue(saw_collect)
        # Coletou o acessível em (2, 0), ganhou velocidade e não travou no isolado em (0, 2)
        self.assertEqual(gs.grid_walls[0][2], Wall.EMPTY)
        self.assertEqual(p1.speed_powerups, 1)
        self.assertEqual(p1.speed, SPEED_TIERS[1])
        self.assertEqual(gs.grid_walls[2][0], Wall.POWERUP_BOMB_UP)

    def test_fsm_escapes_incoming_sudden_death_block(self) -> None:
        from core.vos.gamestate import SuddenDeathConfig

        agent = DeterministicAgent()
        p1 = make_player(1, 0.0, 0.0)
        p1.controller = agent
        sd = SuddenDeathConfig(
            enabled=True,
            start_tick=25,
            max_ticks=500,
            cell_interval_ticks=15,
            ring_pause_ticks=60,
        )
        gs = Gamestate(
            width=3,
            height=3,
            grid_walls=[[Wall.EMPTY] * 3 for _ in range(3)],
            flames_grid=[[-1] * 3 for _ in range(3)],
            players=[p1],
            sudden_death=sd,
        )
        # Simula 35 ticks: bloco cai em (0, 0) no tick 25, agente deve ter saído para o centro vivo
        for _ in range(35):
            update_gamestate(gs)

        self.assertEqual(gs.grid_walls[0][0], Wall.CONCRETE)
        self.assertTrue(p1.alive)
        self.assertNotEqual(p1.pos.grid(), (0, 0))


if __name__ == "__main__":
    unittest.main()
