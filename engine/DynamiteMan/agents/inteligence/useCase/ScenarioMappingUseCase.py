from agents.inteligence.useCase.CenarioMapping import ScenarioMapping
from agents.inteligence.useCase.CenarioMapping import ScenarioMapping
from agents.inteligence.ports.portsIn.CenarioMappingInputPort import ScenarioMappingPort
from agents.utils import player_cell
from core.commands.gamerules import is_flame
from core.vos.gamestate import Gamestate
from core.vos.walls import POWERUPS, Wall

from agents.inteligence.useCase.AreaDensityUseCase import AreaDensity


class ScenarioMappingUseCase(ScenarioMappingPort):

    def __init__(self, tamanhoArea: int = 3):

        if tamanhoArea <= 0:
            raise ValueError("O tamanho da área deve ser positivo.")

        self.tamanhoArea = tamanhoArea

    def mapear(self, state: Gamestate) -> ScenarioMapping:

        vivos = [p for p in state.players if p.alive]

        posicoes = {p.id: p.pos for p in vivos}

        personagensPorArea = {}

        for p in vivos:

            x, y = player_cell(p)

            origem = self.origemArea(x, y)

            personagensPorArea.setdefault(
                origem, []
            ).append(p.id)

        obstaculos = set()
        chamas = set()
        powerUps = {}
        obstaculosPorArea = {}

        for y, linha in enumerate(state.grid_walls):

            for x, wall in enumerate(linha):

                if wall in (Wall.CONCRETE, Wall.BOX):

                    obstaculos.add((x, y))

                    origem = self.origemArea(x, y)

                    obstaculosPorArea[origem] = (
                        obstaculosPorArea.get(origem, 0) + 1
                    )

                if wall in POWERUPS:

                    powerUps[(x, y)] = wall

                if is_flame(state, x, y):

                    chamas.add((x, y))

        areas = tuple(

            AreaDensity(
                origem=(x, y),

                largura=min(
                    self.tamanhoArea, state.width - x
                ),

                altura=min(
                    self.tamanhoArea, state.height - y
                ),

                personagens=tuple(
                    personagensPorArea.get((x, y), [])
                ),

                quantidadeObstaculos=(
                    obstaculosPorArea.get((x, y), 0)
                )
            )

            for y in range(0, state.height, self.tamanhoArea)
            for x in range(0, state.width, self.tamanhoArea)
        )

        return ScenarioMapping(

            tick=state.current_tick,

            largura=state.width,
            altura=state.height,

            posicoesPersonagens=posicoes,
            areas=areas,

            obstaculos=frozenset(obstaculos),

            bombas=frozenset(
                b.pos.grid() for b in state.bombs
            ),

            chamasAtivas=frozenset(chamas),

            powerUps=powerUps
        )

    def origemArea(
        self,
        x: int,
        y: int
    ) -> tuple[int, int]:

        tamanho = self.tamanhoArea

        return (
            x // tamanho * tamanho,
            y // tamanho * tamanho
        )