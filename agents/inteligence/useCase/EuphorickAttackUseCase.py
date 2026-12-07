from agents.inteligence.ports.portsIn.CenarioMappingInputPort import ScenarioMappingPort
from agents.inteligence.useCase.ScenarioMappingUseCase import ScenarioMappingUseCase

from agents.pathfinding import (
    find_escape_path,
    path_to_actions,
    temporal_astar
)

from agents.utils import (
    Cell,
    WorldTimeline,
    build_world_timeline,
    get_player,
    neighbors,
    player_cell
)

from core.commands.gamerules import apply_tick, clone
from core.vos.action import Action
from core.vos.gamestate import Gamestate


class EuphoricAttackUseCase:

    def __init__(
        self,
        percepcao: ScenarioMappingPort | None = None
    ):
        self.percepcao = (
            percepcao if percepcao is not None
            else ScenarioMappingUseCase()
        )

    def decidir(
        self,
        state: Gamestate,
        player_id: int,
        timeline: WorldTimeline | None = None,
        caminho: list[Cell] | None = None,
    ) -> Action:

        jogador = get_player(state, player_id)

        if not jogador.alive:
            return Action.IDLE

        origem = player_cell(jogador)

        timeline = timeline if timeline is not None else build_world_timeline(state)

        # Prioridade 1: evitar explosões

        if timeline.is_cell_ever_in_danger(origem):

            fuga = find_escape_path(
                timeline,
                jogador,
                start=origem
            )

            return self.primeiraAcao(fuga)

        # A FSM pode fornecer o caminho que já calculou na seleção do modo.
        if caminho is None:
            caminho = self.planejarAproximacao(state, player_id, timeline)

        if caminho is None:
            return Action.IDLE

        if len(caminho) == 1:
            if self.podePlantarComSeguranca(state, player_id):
                return Action.BOMB
            return Action.IDLE

        return self.primeiraAcao(caminho)

    def planejarAproximacao(
        self,
        state: Gamestate,
        player_id: int,
        timeline: WorldTimeline,
    ) -> list[Cell] | None:
        """Retorna o menor caminho temporal até uma célula vizinha de um adversário."""
        jogador = get_player(state, player_id)
        origem = player_cell(jogador)
        cenario = self.percepcao.mapear(state)
        melhorCaminho = None

        for adversarioId, posicao in cenario.posicoesPersonagens.items():
            if adversarioId == player_id:
                continue

            for destino in neighbors(state, posicao.grid()):
                caminho = temporal_astar(
                    timeline, jogador, origem, destino, require_safe_goal=True
                )
                if caminho is not None and (
                    melhorCaminho is None or len(caminho) < len(melhorCaminho)
                ):
                    melhorCaminho = caminho

        return melhorCaminho

    def podePlantarComSeguranca(
        self,
        state: Gamestate,
        player_id: int
    ) -> bool:

        jogador = get_player(state, player_id)

        if jogador.active_bombs >= jogador.bomb_capacity:
            return False

        if any(
            b.pos.grid() == player_cell(jogador)
            for b in state.bombs
        ):
            return False

        # Simula a colocação da bomba

        sim = clone(state)

        apply_tick(sim, {player_id: [Action.BOMB]})

        jogadorSim = get_player(sim, player_id)

        if not jogadorSim.alive or not any(
            b.owner_id == player_id
            and b.pos.grid() == player_cell(jogadorSim)
            for b in sim.bombs
        ):
            return False

        timeline = build_world_timeline(sim)

        fuga = find_escape_path(timeline, jogadorSim)

        return fuga is not None and len(fuga) > 1

    @staticmethod
    def primeiraAcao(
        caminho: list[tuple[int, int]] | None
    ) -> Action:

        if caminho is None or len(caminho) < 2:
            return Action.IDLE

        return path_to_actions(caminho)[0]