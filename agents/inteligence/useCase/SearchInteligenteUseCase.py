from threading import Thread

from agents.inteligence.ports.portsIn.searchInteligence import SearchInteligence
from agents.inteligence.model.Tesouro import Tesouro
from core.vos.walls import Wall
from core.vos.position import Position


class SearchInteligenteUseCase(SearchInteligence):

    POWERUPS = {
        Wall.POWERUP_HIP_O1,
        Wall.POWERUP_HIP_O2,
        Wall.POWERUP_HIP_O3
    }

    def coleta(
        self,
        grid: list[list[Wall]],
        posicaoPersonagem: Position
    ) -> list[Tesouro]:

        threads: list[Thread] = []

        resultados: list[list[Tesouro]] = [
            [] for _ in grid
        ]

        # Cria uma thread para cada linha
        for y, linha in enumerate(grid):

            thread = Thread(
                target=self.procurarNaLinha,
                args=(linha, y, resultados[y])
            )

            threads.append(thread)
            thread.start()

        # Aguarda todas as threads terminarem
        for thread in threads:
            thread.join()

        # Unifica os resultados
        tesouros = [
            tesouro
            for resultado in resultados
            for tesouro in resultado
        ]

        # Ordena pela proximidade do personagem
        tesouros.sort(
            key=lambda tesouro: self.calcularDistancia(
                tesouro,
                posicaoPersonagem
            )
        )

        return tesouros

    def procurarNaLinha(
        self,
        linha: list[Wall],
        y: int,
        resultados: list[Tesouro]
    ) -> None:

        for x, wall in enumerate(linha):

            if wall in self.POWERUPS:

                tesouro = Tesouro(
                    coordenadas=(x, y),
                    bau=wall
                )

                resultados.append(tesouro)

    def calcularDistancia(
        self,
        tesouro: Tesouro,
        posicaoPersonagem: Position
    ) -> float:

        x, y = tesouro.coordenadas

        return (
            abs(x - posicaoPersonagem.x)
            + abs(y - posicaoPersonagem.y)
        )