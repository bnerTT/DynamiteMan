import os
import pickle
import random

from agents.qlearning.rl_utils import (
    can_plant_safely,
    encode_state,
    get_safe_actions,
)
from agents.utils import build_world_timeline, get_player, is_centered
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.gamestate import Gamestate

ACTIONS: list[Action] = [
    Action.UP,
    Action.DOWN,
    Action.LEFT,
    Action.RIGHT,
    Action.BOMB,
    Action.IDLE,
]
ACTION_TO_IDX: dict[Action, int] = {a: i for i, a in enumerate(ACTIONS)}


class QLearningAgent(Controller):
    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        training: bool = True,
    ) -> None:
        self.q_table: dict[tuple, list[float]] = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = training
        self.current_action: Action = Action.IDLE

    def _get_q_values(self, state_key: tuple) -> list[float]:
        if state_key not in self.q_table:
            self.q_table[state_key] = [0.0] * len(ACTIONS)
        return self.q_table[state_key]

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

        me = get_player(state, player_id)
        if not me.alive:
            return [Action.IDLE]

        # Entre dois blocos, mantém o movimento até centralizar na próxima célula
        if not is_centered(me):
            return [self.current_action]

        timeline = build_world_timeline(state)
        plant_ok = can_plant_safely(state, me)
        state_key = encode_state(state, player_id, timeline=timeline, can_bomb=plant_ok)
        allowed = get_safe_actions(state, player_id, timeline=timeline, can_bomb=plant_ok)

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
    def load(cls, path: str, training: bool = False) -> "QLearningAgent":
        agent = cls(epsilon=0.0, training=training)
        with open(path, "rb") as f:
            agent.q_table = pickle.load(f)
        return agent
