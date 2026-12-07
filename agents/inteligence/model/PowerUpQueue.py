from agents.inteligence.model.Tesouro import Tesouro
from agents.inteligence.ports.portsIn.searchInteligence import SearchInteligence
from core.vos.position import Position
from core.vos.walls import Wall


class PowerUpQueue:

    def __init__(self, search: SearchInteligence):
        self.search = search
        self._fila: list[Tesouro] = []
        self._ultimo_grid = None

    def atualizar(
        self,
        grid: list[list[Wall]],
        posicao: Position
    ) -> None:

        snapshot = tuple(tuple(linha) for linha in grid)

        if snapshot == self._ultimo_grid:
            return

        encontrados = self.search.coleta(grid, posicao)

        # Remove PowerUps que não existem mais
        self._fila = [
            t for t in self._fila if t in encontrados
        ]

        # Adiciona novos PowerUps ao final da fila
        self._fila.extend(
            t for t in encontrados if t not in self._fila
        )

        self._ultimo_grid = snapshot

    def proximo(self) -> Tesouro | None:

        return self._fila[0] if self._fila else None