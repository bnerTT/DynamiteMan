from collections import deque
import os
import pickle
import random

from agents.pathfinding import find_action_sequence
from agents.qlearning.rl_utils import (
    can_plant_safely,
    encode_state,
    get_safe_actions,
    is_enemy_in_blast_line,
)
from agents.qlearning.voronoi import (
    best_territory_action,
    compute_voronoi,
    is_cornered,
)
from agents.utils import (
    Cell,
    WorldTimeline,
    build_world_timeline,
    get_enemies,
    get_player,
    is_centered,
    is_in_danger,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.commands.gamerules import MOVE_DELTAS, is_walkable
from core.entities.player import Player
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from core.vos.walls import Wall

ACTIONS: list[Action] = [
    Action.UP,
    Action.DOWN,
    Action.LEFT,
    Action.RIGHT,
    Action.BOMB,
    Action.IDLE,
]
ACTION_TO_IDX: dict[Action, int] = {a: i for i, a in enumerate(ACTIONS)}
LOOP_WINDOW = 8
LOOP_MAX_UNIQUE_CELLS = 3
BREAKOUT_PLAN_STEPS = 4


class QLearningAgent(Controller):
    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        training: bool = True,
        eval_epsilon: float = 0.03,
        use_voronoi: bool = True,
    ) -> None:
        self.q_table: dict[tuple, list[float]] = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = training
        self.eval_epsilon = eval_epsilon
        self.use_voronoi = use_voronoi
        self.qtable_path: str = ""
        self.current_action: Action = Action.IDLE
        self.recent_cells: deque[Cell] = deque(maxlen=LOOP_WINDOW)
        self.breakout_plan: deque[Action] = deque()
        self.last_record_tick: int = -999
        # Telemetria visual do Voronoi (lida pelo visualizador sem alterar o motor)
        self.voronoi_active: bool = False
        self.voronoi_reason: str = ""
        self.voronoi_target_action: Action | None = None
        self.voronoi_hold_ticks: int = 0
        self.last_voronoi_area: int = 0

    def _table_expects_voronoi_key(self) -> bool:
        """Detecta se a Q-Table carregada usa chaves de 8 elementos (com Voronoi) ou 7 (sem)."""
        if self.q_table:
            sample_key = next(iter(self.q_table))
            return len(sample_key) >= 8
        return self.use_voronoi

    def set_voronoi(self, enabled: bool) -> None:
        """Ativa ou desativa o uso do algoritmo de Voronoi neste agente em tempo real."""
        self.use_voronoi = enabled
        if not enabled:
            self.voronoi_active = False
            self.voronoi_reason = ""
            self.voronoi_target_action = None
            self.voronoi_hold_ticks = 0

    def reload_qtable(self, path: str) -> None:
        """Substitui a Q-Table do agente em tempo real carregando outro arquivo `.pkl`."""
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
        self.qtable_path = path
        self.breakout_plan.clear()
        self.recent_cells.clear()
        self.voronoi_active = False
        self.voronoi_reason = ""
        self.voronoi_target_action = None
        self.voronoi_hold_ticks = 0

    def _get_q_values(self, state_key: tuple) -> list[float]:
        if state_key not in self.q_table:
            self.q_table[state_key] = [0.0] * len(ACTIONS)
        return self.q_table[state_key]

    def _record_cell(self, curr_cell: Cell, current_tick: int, step_ticks: int) -> None:
        """Registra a célula atual no histórico de detecção de loop (1 entrada por macro-passo)."""
        if (
            not self.recent_cells
            or curr_cell != self.recent_cells[-1]
            or (current_tick - self.last_record_tick) >= step_ticks
        ):
            self.recent_cells.append(curr_cell)
            self.last_record_tick = current_tick

    def _is_looping(self) -> bool:
        """True se nos últimos LOOP_WINDOW passos o agente ficou preso em poucas células."""
        return (
            len(self.recent_cells) == LOOP_WINDOW
            and len(set(self.recent_cells)) <= LOOP_MAX_UNIQUE_CELLS
        )

    def _next_cell_for(self, curr: Cell, act: Action) -> Cell:
        if act in MOVE_DELTAS:
            dx, dy, _ = MOVE_DELTAS[act]
            return (curr[0] + dx, curr[1] + dy)
        return curr

    def _plan_breakout(
        self,
        state: Gamestate,
        player_id: int,
        me: Player,
        timeline: WorldTimeline,
        allowed: list[Action],
    ) -> Action | None:
        """Monta um plano de vários passos (A* temporal da develop) para contornar obstáculos e quebrar o loop."""
        curr = player_cell(me)
        prev_cell = self.recent_cells[-2] if len(self.recent_cells) >= 2 else None

        # 1. Se já há inimigo na linha de explosão e é seguro plantar, ataca imediatamente
        if Action.BOMB in allowed and is_enemy_in_blast_line(
            state, curr[0], curr[1], player_id
        ):
            self.recent_cells.clear()
            return Action.BOMB

        # 2. Busca rotas até vizinhos dos inimigos via A* temporal, priorizando rotas que NÃO voltam para prev_cell
        enemies = get_enemies(state, player_id)
        best_non_backtrack: list[Action] | None = None
        best_any: list[Action] | None = None

        if enemies:
            enemies.sort(
                key=lambda e: abs(player_cell(e)[0] - curr[0])
                + abs(player_cell(e)[1] - curr[1])
            )
            for enemy in enemies:
                ecell = player_cell(enemy)
                goals = [
                    nb
                    for nb in neighbors(state, ecell)
                    if is_walkable(state, nb[0], nb[1], me)
                ]
                goals.sort(
                    key=lambda g: abs(g[0] - curr[0]) + abs(g[1] - curr[1])
                )
                for goal in goals:
                    if goal == curr:
                        if Action.BOMB in allowed:
                            self.recent_cells.clear()
                            return Action.BOMB
                        continue
                    seq = find_action_sequence(timeline, me, goal, start=curr)
                    if not seq or seq[0] not in allowed or seq[0] == Action.IDLE:
                        continue
                    if best_any is None or len(seq) < len(best_any):
                        best_any = seq
                    if self._next_cell_for(curr, seq[0]) != prev_cell:
                        if best_non_backtrack is None or len(seq) < len(best_non_backtrack):
                            best_non_backtrack = seq

        chosen_seq = best_non_backtrack if best_non_backtrack is not None else best_any
        if chosen_seq:
            # Compromete-se com até BREAKOUT_PLAN_STEPS passos para contornar o pilar completamente
            plan = [a for a in chosen_seq[:BREAKOUT_PLAN_STEPS] if a != Action.IDLE]
            if plan:
                first = plan[0]
                self.breakout_plan = deque(plan[1:])
                self.recent_cells.clear()
                return first

        # 3. Fallback: escolhe um movimento seguro que não volte para a célula anterior
        non_backtrack = [
            act
            for act in allowed
            if act in MOVE_DELTAS and self._next_cell_for(curr, act) != prev_cell
        ]
        if non_backtrack:
            self.recent_cells.clear()
            return random.choice(non_backtrack)

        move_only = [a for a in allowed if a in MOVE_DELTAS]
        if move_only:
            self.recent_cells.clear()
            return random.choice(move_only)

        return None

    def choose_action_index(
        self,
        state_key: tuple,
        allowed_actions: list[Action] | None = None,
    ) -> int:
        """Escolhe o índice da ação usando política epsilon-greedy sobre as ações seguras."""
        allowed_indices = (
            [ACTION_TO_IDX[a] for a in allowed_actions if a in ACTION_TO_IDX]
            if allowed_actions
            else list(range(len(ACTIONS)))
        )
        if not allowed_indices:
            allowed_indices = list(range(len(ACTIONS)))

        if self.training and random.random() < self.epsilon:
            return random.choice(allowed_indices)

        q_vals = self._get_q_values(state_key)
        max_q = max(q_vals[i] for i in allowed_indices)
        best_indices = [i for i in allowed_indices if q_vals[i] == max_q]
        return random.choice(best_indices)

    def learn(
        self,
        state_key: tuple,
        action_idx: int,
        reward: float,
        next_state_key: tuple,
        done: bool,
        next_allowed_actions: list[Action] | None = None,
    ) -> None:
        """Atualiza a Q-Table pela equação de Bellman."""
        q_vals = self._get_q_values(state_key)
        if done:
            best_next = 0.0
        else:
            next_q = self._get_q_values(next_state_key)
            allowed_next = (
                [ACTION_TO_IDX[a] for a in next_allowed_actions if a in ACTION_TO_IDX]
                if next_allowed_actions
                else list(range(len(ACTIONS)))
            )
            best_next = (
                max(next_q[i] for i in allowed_next)
                if allowed_next
                else max(next_q)
            )

        target = reward + self.gamma * best_next
        q_vals[action_idx] += self.alpha * (target - q_vals[action_idx])

    def get_actions(self, state: Gamestate, player_id: int) -> list[Action]:
        """Chamado pelo jogo a cada tick (usado após o treino, no main.py)."""
        if state.current_tick == 0:
            self.current_action = Action.IDLE
            self.recent_cells.clear()
            self.breakout_plan.clear()
            self.last_record_tick = -999
            self.voronoi_active = False
            self.voronoi_reason = ""
            self.voronoi_target_action = None
            self.voronoi_hold_ticks = 0
            self.last_voronoi_area = 0

        if self.voronoi_hold_ticks > 0:
            self.voronoi_hold_ticks -= 1
            if self.voronoi_hold_ticks == 0:
                self.voronoi_active = False
                self.voronoi_reason = ""
                self.voronoi_target_action = None

        me = get_player(state, player_id)
        if not me.alive:
            self.voronoi_active = False
            self.voronoi_hold_ticks = 0
            return [Action.IDLE]

        # Entre dois blocos, mantém o movimento até centralizar na próxima célula
        if not is_centered(me):
            return [self.current_action]

        curr_cell = player_cell(me)
        self._record_cell(curr_cell, state.current_tick, ticks_per_cell(me))

        timeline = build_world_timeline(state)
        voronoi = compute_voronoi(state) if self.use_voronoi else None
        self.last_voronoi_area = (
            voronoi.areas.get(player_id, 0) if voronoi is not None else 0
        )
        plant_ok = can_plant_safely(state, me, timeline=timeline)
        expects_voronoi_key = self._table_expects_voronoi_key()
        state_key = encode_state(
            state,
            player_id,
            timeline=timeline,
            can_bomb=plant_ok,
            voronoi=voronoi,
            include_voronoi=expects_voronoi_key,
            force_cornered_false=not self.use_voronoi,
        )
        allowed = get_safe_actions(
            state, player_id, timeline=timeline, can_bomb=plant_ok
        )

        chosen: Action | None = None
        in_danger = is_in_danger(me, timeline)

        # Em perigo, aborta qualquer plano de contorno para priorizar a fuga
        if in_danger:
            self.breakout_plan.clear()
        elif self.breakout_plan:
            # Se já alcançou linha de tiro do inimigo durante o contorno, ataca imediatamente
            if Action.BOMB in allowed and is_enemy_in_blast_line(
                state, curr_cell[0], curr_cell[1], player_id
            ):
                self.breakout_plan.clear()
                chosen = Action.BOMB
            else:
                planned = self.breakout_plan.popleft()
                if planned in allowed:
                    chosen = planned
                else:
                    self.breakout_plan.clear()

        # Anti-encurralamento via Voronoi (somente se Voronoi estiver ativado no agente)
        if (
            self.use_voronoi
            and voronoi is not None
            and chosen is None
            and not in_danger
            and is_cornered(voronoi, player_id, threshold=4)
        ):
            if Action.BOMB in allowed and is_enemy_in_blast_line(
                state, curr_cell[0], curr_cell[1], player_id
            ):
                chosen = Action.BOMB
                self.voronoi_active = True
                self.voronoi_reason = "VORONOI: BOMBA"
                self.voronoi_target_action = chosen
                self.voronoi_hold_ticks = 35
            else:
                escape_corner = best_territory_action(state, player_id, allowed)
                if escape_corner is not None:
                    chosen = escape_corner
                    self.voronoi_active = True
                    self.voronoi_reason = "VORONOI: FUGIR"
                    self.voronoi_target_action = chosen
                    self.voronoi_hold_ticks = 35
                elif Action.BOMB in allowed and any(
                    state.grid_walls[ny][nx] == Wall.BOX
                    for nx, ny in neighbors(state, curr_cell)
                ):
                    chosen = Action.BOMB
                    self.voronoi_active = True
                    self.voronoi_reason = "VORONOI: CAIXA"
                    self.voronoi_target_action = chosen
                    self.voronoi_hold_ticks = 35

        # Quebra ciclos de oscilação quando fora de perigo
        if chosen is None and not in_danger and self._is_looping():
            chosen = self._plan_breakout(state, player_id, me, timeline, allowed)

        # Pequena chance de desempate aleatório em movimentos seguros para quebrar simetria
        if (
            chosen is None
            and not self.training
            and not in_danger
            and self.eval_epsilon > 0.0
            and random.random() < self.eval_epsilon
        ):
            safe_moves = [a for a in allowed if a in MOVE_DELTAS]
            if safe_moves:
                chosen = random.choice(safe_moves)

        if chosen is None:
            idx = self.choose_action_index(state_key, allowed_actions=allowed)
            chosen = ACTIONS[idx]

        # Se escolheu plantar bomba ou ficar parado, não precisa repetir na próxima janela
        self.current_action = (
            chosen if chosen not in (Action.BOMB, Action.IDLE) else Action.IDLE
        )
        return [chosen]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    @classmethod
    def load(
        cls,
        path: str,
        training: bool = False,
        eval_epsilon: float = 0.03,
        use_voronoi: bool = True,
    ) -> "QLearningAgent":
        agent = cls(
            epsilon=0.0,
            training=training,
            eval_epsilon=eval_epsilon,
            use_voronoi=use_voronoi,
        )
        with open(path, "rb") as f:
            agent.q_table = pickle.load(f)
        agent.qtable_path = path
        return agent
