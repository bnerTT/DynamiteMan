from dataclasses import dataclass
from core.vos.walls import Wall


@dataclass
class Tesouro:
    coordenadas: tuple[int, int]
    bau: Wall