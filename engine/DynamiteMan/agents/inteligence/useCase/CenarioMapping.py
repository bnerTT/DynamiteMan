from dataclasses import dataclass

from agents.inteligence.useCase.AreaDensityUseCase import AreaDensity
from core.vos.position import Position
from core.vos.walls import Wall


@dataclass
class ScenarioMapping:

    tick: int
    largura: int
    altura: int

    posicoesPersonagens: dict[int, Position]
    areas: tuple[AreaDensity, ...]

    obstaculos: frozenset[tuple[int, int]]
    bombas: frozenset[tuple[int, int]]
    chamasAtivas: frozenset[tuple[int, int]]

    powerUps: dict[tuple[int, int], Wall]

    def distanciasManhattan(
        self,
        personagemId: int
    ) -> dict[int, float]:

        origem = self.posicoesPersonagens[personagemId]

        return {
            id_: abs(pos.x - origem.x) + abs(pos.y - origem.y)

            for id_, pos in self.posicoesPersonagens.items()
            if id_ != personagemId
        }