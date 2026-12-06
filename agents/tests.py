import unittest

from agents.pathfinding import (
    can_safely_plant_bomb,
    check_mate,
    find_action_sequence,
    find_escape_path,
    path_to_actions,
    safe_actions,
    safe_move_actions,
    temporal_astar,
)
from agents.utils import (
    build_world_timeline,
    get_enemies,
    get_player,
    is_centered,
    is_in_danger,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.commands.gamerules import (
    FIRE_DURATION_TICKS,
    apply_tick,
    clone,
    is_flame,
)
from core.entities.bomb import Bomb
from core.tests.tests import make_player
from core.vos.action import Action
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


class TestWorldTimeline(unittest.TestCase):
    def setUp(self) -> None:
        self.p1 = make_player(1, 0.0, 0.0)
        self.gs = Gamestate(
            width=5,
            height=3,
            grid_walls=[[Wall.EMPTY] * 5 for _ in range(3)],
            flames_grid=[[-1] * 5 for _ in range(3)],
            players=[self.p1],
        )

    def test_mapa_sem_eventos_tem_apenas_tick_zero(self) -> None:
        timeline = build_world_timeline(self.gs)
        self.assertEqual(timeline.ticks, [0])
        self.assertEqual(timeline.horizon, 0)
        self.assertTrue(timeline.is_safe_during((0, 0), 0, 100))
        self.assertFalse(is_in_danger(self.p1, timeline))

    def test_multiplas_janelas_preservam_brecha_segura(self) -> None:
        # Fogo ativo em (1, 0) apaga no tick 6; bomba em (1, 0) explode no tick 50
        self.gs.flames_grid[0][1] = 5
        self.gs.bombs = [
            Bomb(id=1, owner_id=1, pos=Position(1, 0), fuse_ticks=50, blast_radius=1)
        ]

        timeline = build_world_timeline(self.gs)
        self.assertEqual(timeline.ticks, [0, 6, 50, 50 + FIRE_DURATION_TICKS + 1])

        self.assertFalse(timeline.is_safe_during((1, 0), 0, 5))
        self.assertTrue(timeline.is_safe_during((1, 0), 6, 49))
        self.assertFalse(timeline.is_safe_during((1, 0), 45, 55))
        self.assertTrue(
            timeline.is_safe_during((1, 0), 50 + FIRE_DURATION_TICKS + 1, 100)
        )

    def test_reacao_em_cadeia_mesmo_com_id_repetido(self) -> None:
        # Duas bombas com o mesmo id (plantadas no mesmo tick) em reação em cadeia
        b1 = Bomb(id=10, owner_id=1, pos=Position(1, 0), fuse_ticks=10, blast_radius=2)
        b2 = Bomb(id=10, owner_id=2, pos=Position(3, 0), fuse_ticks=90, blast_radius=2)
        self.gs.bombs = [b1, b2]

        timeline = build_world_timeline(self.gs)
        self.assertEqual(timeline.ticks, [0, 10, 10 + FIRE_DURATION_TICKS + 1])
        # (4, 0) só é atingida pela reação em cadeia de b2 no tick 10
        self.assertFalse(timeline.is_safe_during((4, 0), 10, 10))
        self.assertTrue(timeline.is_safe_during((4, 0), 0, 9))

    def test_caixa_destruida_libera_passagem_e_explosao_futura(self) -> None:
        # Caixa em (2, 0) bloqueia b2 inicialmente, mas b1 a destrói no tick 10
        self.gs.grid_walls[0][2] = Wall.BOX
        b1 = Bomb(id=1, owner_id=1, pos=Position(1, 0), fuse_ticks=10, blast_radius=1)
        b2 = Bomb(id=2, owner_id=1, pos=Position(1, 0), fuse_ticks=50, blast_radius=3)
        self.gs.bombs = [b1]

        # Testando com b2 como extra_bomb
        timeline = build_world_timeline(self.gs, extra_bombs=[b2])

        # Antes de t=10, (2, 0) é caixa (não caminhável); depois de t=10, vira EMPTY
        self.assertFalse(timeline.is_walkable_during((2, 0), 0, 9, self.p1))
        self.assertTrue(timeline.is_walkable_during((2, 0), 10, 49, self.p1))

        # Como a caixa em (2, 0) já foi destruída no tick 10, b2 no tick 50 alcança (4, 0)
        self.assertTrue(timeline.is_safe_during((4, 0), 0, 49))
        self.assertFalse(timeline.is_safe_during((4, 0), 50, 50))

        # Estado original e extra_bomb não podem ser mutados
        self.assertEqual(self.gs.grid_walls[0][2], Wall.BOX)
        self.assertEqual(len(self.gs.bombs), 1)
        self.assertEqual(b2.fuse_ticks, 50)

    def test_equivalencia_tick_a_tick_com_motor(self) -> None:
        # Cenário complexo: fogo ativo + caixa + 2 bombas (1 delas atingida após caixa quebrar)
        self.gs.grid_walls[0][2] = Wall.BOX
        self.gs.grid_walls[1][1] = Wall.CONCRETE
        self.gs.flames_grid[2][0] = 7
        self.gs.bombs = [
            Bomb(id=1, owner_id=1, pos=Position(1, 0), fuse_ticks=15, blast_radius=2),
            Bomb(id=2, owner_id=1, pos=Position(0, 0), fuse_ticks=40, blast_radius=4),
        ]

        timeline = build_world_timeline(self.gs)
        ref = clone(self.gs)

        for t in range(0, 80):
            if t > 0:
                apply_tick(ref, {})
            st = timeline.state_at(t)
            self.assertEqual(st.grid_walls, ref.grid_walls, f"grid_walls divergiu em t={t}")
            self.assertEqual(len(st.bombs), len(ref.bombs), f"bombs divergiu em t={t}")
            for y in range(ref.height):
                for x in range(ref.width):
                    self.assertEqual(
                        is_flame(st, x, y),
                        is_flame(ref, x, y),
                        f"is_flame({x},{y}) divergiu em t={t}",
                    )


class TestTemporalPathfinding(unittest.TestCase):
    def _run_actions(self, gs: Gamestate, player_id: int, actions: list[Action]) -> None:
        player = get_player(gs, player_id)
        step = ticks_per_cell(player)
        for action in actions:
            for _ in range(step):
                apply_tick(gs, {player_id: [action]})

    def test_caminho_desviando_de_concreto_e_execucao_no_motor(self) -> None:
        p1 = make_player(1, 0.0, 0.0)
        gs = Gamestate(
            width=3,
            height=3,
            grid_walls=[
                [Wall.EMPTY, Wall.CONCRETE, Wall.EMPTY],
                [Wall.EMPTY, Wall.CONCRETE, Wall.EMPTY],
                [Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            ],
            flames_grid=[[-1] * 3 for _ in range(3)],
            players=[p1],
        )

        timeline = build_world_timeline(gs)
        path = temporal_astar(timeline, p1, (0, 0), (2, 0))
        self.assertEqual(
            path, [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0)]
        )

        actions = path_to_actions(path)
        self.assertEqual(
            actions,
            [
                Action.DOWN,
                Action.DOWN,
                Action.RIGHT,
                Action.RIGHT,
                Action.UP,
                Action.UP,
            ],
        )

        self._run_actions(gs, 1, actions)
        self.assertTrue(p1.alive)
        self.assertEqual(player_cell(p1), (2, 0))

    def test_espera_fogo_apagar_antes_de_atravessar_corredor(self) -> None:
        # Corredor 3x1 com fogo em (1, 0) apagando no tick 12
        p1 = make_player(1, 0.0, 0.0)
        gs = Gamestate(
            width=3,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1, 11, -1]],
            players=[p1],
        )

        timeline = build_world_timeline(gs)
        actions = find_action_sequence(timeline, p1, (2, 0))
        self.assertIsNotNone(actions)
        assert actions is not None
        # Precisa esperar pelo menos 1 macro-passo (IDLE) antes de avançar para (1, 0)
        self.assertEqual(actions[0], Action.IDLE)
        self.assertEqual(actions[-2:], [Action.RIGHT, Action.RIGHT])

        self._run_actions(gs, 1, actions)
        self.assertTrue(p1.alive)
        self.assertEqual(player_cell(p1), (2, 0))

    def test_espera_bomba_destruir_caixa_para_passar(self) -> None:
        # (1, 0) tem caixa bloqueando o caminho para (2, 0); bomba em (1, 1) destrói no tick 10
        p1 = make_player(1, 0.0, 0.0)
        gs = Gamestate(
            width=3,
            height=2,
            grid_walls=[
                [Wall.EMPTY, Wall.BOX, Wall.EMPTY],
                [Wall.CONCRETE, Wall.EMPTY, Wall.CONCRETE],
            ],
            flames_grid=[[-1] * 3 for _ in range(2)],
            bombs=[
                Bomb(id=1, owner_id=1, pos=Position(1, 1), fuse_ticks=10, blast_radius=1)
            ],
            players=[p1],
        )

        timeline = build_world_timeline(gs)
        actions = find_action_sequence(timeline, p1, (2, 0))
        self.assertIsNotNone(actions)
        assert actions is not None
        self.assertIn(Action.IDLE, actions)

        self._run_actions(gs, 1, actions)
        self.assertTrue(p1.alive)
        self.assertEqual(player_cell(p1), (2, 0))

    def test_action_masking_bloqueia_beco_sem_saida_mortal(self) -> None:
        # Mapa 4x2:
        # (0,0)=CONC  (1,0)=EMPTY(beco!)  (2,0)=CONC  (3,0)=CONC
        # (0,1)=CONC  (1,1)=PLAYER+BOMB   (2,1)=EMPTY (3,1)=EMPTY(seguro!)
        # Bomba em (1,1) com fuse=25 e raio=1:
        # - Se subir para (1,0), leva 10 ticks pra subir e não volta a tempo de sair do raio -> MORRE!
        # - Se ficar parado (IDLE), morre em (1,1)!
        # - Só ir para RIGHT ((2,1) -> (3,1)) permite sobreviver!
        p1 = make_player(1, 1.0, 1.0)
        gs = Gamestate(
            width=4,
            height=2,
            grid_walls=[
                [Wall.CONCRETE, Wall.EMPTY, Wall.CONCRETE, Wall.CONCRETE],
                [Wall.CONCRETE, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY],
            ],
            flames_grid=[[-1] * 4 for _ in range(2)],
            bombs=[
                Bomb(id=1, owner_id=1, pos=Position(1, 1), fuse_ticks=25, blast_radius=1)
            ],
            players=[p1],
        )

        timeline = build_world_timeline(gs)
        allowed = safe_move_actions(timeline, p1)
        self.assertEqual(allowed, [Action.RIGHT])

    def test_find_escape_path_detecta_fuga_ou_morte_inevitavel(self) -> None:
        p1 = make_player(1, 0.0, 0.0)
        # Corredor 2x1: se plantar bomba com raio 2, nenhuma célula escapa
        gs = Gamestate(
            width=2,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1, -1]],
            players=[p1],
        )
        hypothetical = Bomb(
            id=99, owner_id=1, pos=Position(0, 0), fuse_ticks=40, blast_radius=2
        )
        timeline = build_world_timeline(gs, extra_bombs=[hypothetical])
        self.assertIsNone(find_escape_path(timeline, p1))

    def test_safe_actions_filtra_action_bomb(self) -> None:
        # Corredor 2x1: plantar bomba com raio 2 mata o próprio jogador -> BOMB bloqueada
        p1 = make_player(1, 0.0, 0.0)
        gs_trap = Gamestate(
            width=2,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1, -1]],
            players=[p1],
        )
        self.assertFalse(can_safely_plant_bomb(gs_trap, p1))
        self.assertNotIn(Action.BOMB, safe_actions(gs_trap, p1))

        # Mapa 4x1: há célula segura em (3, 0) -> BOMB permitida
        gs_open = Gamestate(
            width=4,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1, -1, -1, -1]],
            players=[p1],
        )
        self.assertTrue(can_safely_plant_bomb(gs_open, p1))
        self.assertIn(Action.BOMB, safe_actions(gs_open, p1))

        # Sem capacidade de bomba -> BOMB bloqueada
        p1.active_bombs = p1.bomb_capacity
        self.assertFalse(can_safely_plant_bomb(gs_open, p1))
        self.assertNotIn(Action.BOMB, safe_actions(gs_open, p1))

    def test_check_mate_prende_inimigo_em_beco(self) -> None:
        # Inimigo p2 está no fundo do beco (0, 0); plantar bomba em (1, 0) sela a única saída
        p1 = make_player(1, 2.0, 0.0)
        p2 = make_player(2, 0.0, 0.0)
        gs = Gamestate(
            width=4,
            height=1,
            grid_walls=[[Wall.EMPTY, Wall.EMPTY, Wall.EMPTY, Wall.EMPTY]],
            flames_grid=[[-1, -1, -1, -1]],
            players=[p1, p2],
        )

        # Bomba em (1, 0) bloqueia a saída de p2 e o alcança (raio 2) -> xeque-mate!
        self.assertTrue(check_mate(gs, Position(1, 0), p2))

        # Bomba em (3, 0) não alcança (0, 0) -> p2 continua seguro, não é xeque-mate
        self.assertFalse(check_mate(gs, Position(3, 0), p2))

        # Se p2 já estiver morto, check_mate retorna False
        p2.alive = False
        self.assertFalse(check_mate(gs, Position(1, 0), p2))


if __name__ == "__main__":
    unittest.main(verbosity=2)