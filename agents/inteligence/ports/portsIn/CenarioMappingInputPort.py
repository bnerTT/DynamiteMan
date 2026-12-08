from abc import ABC, abstractmethod

from agents.inteligence.useCase.CenarioMapping import ScenarioMapping
from core.vos.gamestate import Gamestate


class ScenarioMappingPort(ABC):

    @abstractmethod
    def mapear(
        self,
        state: Gamestate
    ) -> ScenarioMapping:
        pass