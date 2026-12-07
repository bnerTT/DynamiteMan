
from dataclasses import dataclass

@dataclass(frozen=True)
class AreaDensity:

    origem: tuple[int, int]
    largura: int
    altura: int
    personagens: tuple[int, ...]
    quantidadeObstaculos: int

    @property
    def quantidadeCelulas(self) -> int:
        return self.largura * self.altura

    @property
    def densidadePersonagens(self) -> float:
        return len(self.personagens) / self.quantidadeCelulas

    @property
    def densidadeObstaculos(self) -> float:
        return self.quantidadeObstaculos / self.quantidadeCelulas