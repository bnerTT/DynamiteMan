from agents.inteligence.ports.portsIn.searchInteligence import SearchInteligence
from agents.inteligence.useCase.SearchInteligenteUseCase import SearchInteligenteUseCase
from agents.inteligence.model.PowerUpQueue import PowerUpQueue

from agents.pathfinding import (
    temporal_astar,
    path_to_actions,
    find_escape_path
)

from agents.utils import (
    build_world_timeline,
    get_player,
    player_cell,
    is_centered,
    ticks_per_cell
)

from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.gamestate import Gamestate


class PowerUpController(Controller):

    def __init__(self, search: SearchInteligence | None = None):

        self.fila = PowerUpQueue(
            search if search is not None
            else SearchInteligenteUseCase()
        )

        self._acao = Action.IDLE
        self._ticks_restantes = 0

    def get_actions(
        self,
        state: Gamestate,
        player_id: int
    ) -> list[Action]:

        player = get_player(state, player_id)

        if not player.alive:
            return [Action.IDLE]

        # Atualiza os objetivos
        self.fila.atualizar(state.grid_walls, player.pos)

        # Continua o movimento anteriormente planejado
        if self._ticks_restantes > 0:

            self._ticks_restantes -= 1

            return [self._acao]

        # Centraliza o personagem antes de planejar
        if not is_centered(player):

            x, y = player_cell(player)

            if abs(player.pos.x - x) > 0.01:
                return [
                    Action.RIGHT
                    if player.pos.x < x
                    else Action.LEFT
                ]

            return [
                Action.DOWN
                if player.pos.y < y
                else Action.UP
            ]

        objetivo = self.fila.proximo()

        timeline = build_world_timeline(state)

        origem = player_cell(player)

        caminho = None

        # Executa o A* existente
        if objetivo is not None:

            caminho = temporal_astar(
                timeline,
                player,
                origem,
                objetivo.coordenadas
            )

        # Trata a ausência de um caminho
        if caminho is None or len(caminho) < 2:

            if timeline.is_cell_ever_in_danger(origem):

                caminho = find_escape_path(
                    timeline,
                    player,
                    start=origem
                )

            else:
                return [Action.IDLE]

        if not caminho or len(caminho) < 2:
            return [Action.IDLE]

        # Converte o caminho em ações
        self._acao = path_to_actions(caminho)[0]

        self._ticks_restantes = ticks_per_cell(player) - 1

        return [self._acao]