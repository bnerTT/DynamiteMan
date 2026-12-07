from agents.inteligence.useCase.EuphorickAttackUseCase import EuphoricAttackUseCase

from agents.utils import (
    get_player,
    is_centered,
    player_cell,
    ticks_per_cell
)

from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.gamestate import Gamestate


class EuphoricAttackController(Controller):

    def __init__(
        self,
        useCase: EuphoricAttackUseCase | None = None
    ):

        self.useCase = (
            useCase if useCase is not None
            else EuphoricAttackUseCase()
        )

        self._acao = Action.IDLE
        self._ticks_restantes = 0

    def get_actions(
        self,
        state: Gamestate,
        player_id: int
    ) -> list[Action]:

        jogador = get_player(state, player_id)

        if not jogador.alive:
            return [Action.IDLE]

        # Continua o movimento anterior

        if self._ticks_restantes > 0:

            self._ticks_restantes -= 1

            return [self._acao]

        # Centraliza o personagem antes de planejar

        if not is_centered(jogador):

            x, y = player_cell(jogador)

            if abs(jogador.pos.x - x) > 0.01:

                return [
                    Action.RIGHT
                    if jogador.pos.x < x
                    else Action.LEFT
                ]

            return [
                Action.DOWN
                if jogador.pos.y < y
                else Action.UP
            ]

        # Consulta a inteligência do agente

        self._acao = self.useCase.decidir(
            state,
            player_id
        )

        if self._acao in (
            Action.UP,
            Action.DOWN,
            Action.LEFT,
            Action.RIGHT
        ):

            self._ticks_restantes = (
                ticks_per_cell(jogador) - 1
            )

        return [self._acao]