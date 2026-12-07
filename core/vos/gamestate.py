from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.entities.bomb import Bomb
from core.vos.walls import Wall

if TYPE_CHECKING:
    from core.entities.player import Player


@dataclass(frozen=True)
class SuddenDeathConfig:
    """Parâmetros do modo Sudden Death (fechamento em espiral do mapa).

    - `start_tick`: tick em que o fechamento começa (ex.: 3600 = 60s a 60 FPS).
    - `max_ticks`: duração máxima da partida; encerra o jogo se atingir esse limite.
    - `cell_interval_ticks`: velocidade (em ticks) entre cada quadrado caindo dentro
      de um mesmo anel/frame (linhas + colunas).
    - `ring_pause_ticks`: intervalo (em ticks) após fechar um anel/frame completo
      (2 linhas [cima e baixo] + 2 colunas [esquerda e direita]) antes de iniciar o próximo.
    - `speedup_factor`: multiplicador aplicado por anel para acelerar o fechamento
      progressivamente (1.0 = velocidade constante; < 1.0 = cada anel fecha mais rápido).
    - `min_cell_interval_ticks`: limite mínimo de ticks por bloco.
    """

    enabled: bool = False
    start_tick: int = 3600
    max_ticks: int = 7200
    cell_interval_ticks: int = 12
    ring_pause_ticks: int = 90
    speedup_factor: float = 0.85
    min_cell_interval_ticks: int = 3


@dataclass
class Gamestate:
    width: int
    height: int
    grid_walls: list[list[Wall]]
    flames_grid: list[list[int]]  # ticks restantes de fogo por pos
    current_tick: int = 0
    bombs: list[Bomb] = field(default_factory=list)
    players: list[Player] = field(default_factory=list)
    game_over: bool = False
    winner_id: int | None = None
    powerup_drop_rate: float = 0.0
    sudden_death: SuddenDeathConfig = field(default_factory=SuddenDeathConfig)
    sudden_death_index: int = 0
    sudden_death_next_tick: int | None = None
    sudden_death_ring: int = 0
