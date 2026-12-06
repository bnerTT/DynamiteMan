from abc import ABC, abstractmethod

from core.vos.walls import Wall
from core.vos.position import Position
from agents.inteligence.model.Tesouro import Tesouro


class SearchInteligence(ABC):

    @abstractmethod
    def coleta(
        self,
        grid: list[list[Wall]],
        posicaoPersonagem: Position
    ) -> list[Tesouro]:
        pass