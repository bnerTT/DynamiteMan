import os
from typing import Final

import pygame

from core.entities.bomb import Bomb
from core.entities.player import Player
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate
from core.vos.walls import POWERUP_SPRITE_PATHS, Wall

EMPTY_SPRITE_PATH: Final = os.path.join("./src/empty.png")
CONCRETE_SPRITE_PATH: Final = os.path.join("./src/concrete.png")
BOX_SPRITE_PATH: Final = os.path.join("./src/box.png")
BOMB_SPRITE_PATH: Final = os.path.join("./src/bomb.breno.png")

EXPLOSION_SPRITE_PATH_BASE: Final = "./src/explosion"
EXPLOSION_SPRITES_NUMBER = 10
EXPLOSION_SPRITES_PER_TICK = 2

PLAYER_SPRITE_PATH_PREFIX: Final = "./src/p"
MAX_PLAYERS: Final = 4

HUD_WIDTH: Final = 250

PLAYER_COLORS: Final[dict[int, tuple[int, int, int]]] = {
    1: (70, 160, 255),
    2: (255, 95, 95),
    3: (80, 220, 120),
    4: (255, 200, 60),
}

POWERUP_FALLBACK_STYLE: Final[dict[Wall, tuple[tuple[int, int, int], str]]] = {
    Wall.POWERUP_BOMB_UP: ((255, 195, 0), "B"),
    Wall.POWERUP_FIRE_UP: ((255, 85, 45), "F"),
    Wall.POWERUP_SPEED_UP: ((0, 210, 255), "S"),
}


class Graphic:
    wall_sprites: dict[Wall, pygame.Surface]
    fire_sprites: list[pygame.Surface]
    player_sprites: dict[int, dict[Direction, pygame.Surface]]

    screen: pygame.Surface
    scale: int = 64

    def __init__(self, scale: int, rows: int, colums: int, hud_width: int = HUD_WIDTH):
        self.scale = scale
        self.grid_width = rows * scale
        self.grid_height = colums * scale
        self.hud_width = hud_width
        self.screen = pygame.display.set_mode(
            (self.grid_width + self.hud_width, self.grid_height)
        )

        self.font = pygame.font.SysFont("Arial", 30, bold=True)
        self.hud_title_font = pygame.font.SysFont("Arial", 20, bold=True)
        self.hud_font = pygame.font.SysFont("Arial", 15, bold=True)
        self.hud_small_font = pygame.font.SysFont("Arial", 13)
        self.tag_font = pygame.font.SysFont("Arial", 14, bold=True)

        self.wall_sprites = {}
        self.wall_sprites[Wall.EMPTY] = pygame.image.load(EMPTY_SPRITE_PATH)
        self.wall_sprites[Wall.CONCRETE] = pygame.image.load(CONCRETE_SPRITE_PATH)
        self.wall_sprites[Wall.BOX] = pygame.image.load(BOX_SPRITE_PATH)
        self._load_powerup_sprites()

        raw_bomb = pygame.image.load(BOMB_SPRITE_PATH)
        self.bomb_sprite = pygame.transform.scale(raw_bomb, (self.scale, self.scale))

        self.load_explosion_sprites()
        self.load_player_sprites()

    def _load_powerup_sprites(self) -> None:
        """Carrega ./src/powerup_*.png se existir; caso contrário, gera ícone fallback."""
        for wall_enum, path in POWERUP_SPRITE_PATHS.items():
            if os.path.exists(path):
                img = pygame.image.load(path)
                self.wall_sprites[wall_enum] = pygame.transform.scale(
                    img, (self.scale, self.scale)
                )
            else:
                color, letter = POWERUP_FALLBACK_STYLE[wall_enum]
                surface = self.wall_sprites[Wall.EMPTY].copy()
                cx, cy = surface.get_width() // 2, surface.get_height() // 2
                radius = min(cx, cy) // 2
                pygame.draw.circle(surface, color, (cx, cy), radius)
                pygame.draw.circle(surface, (255, 255, 255), (cx, cy), radius, 2)
                label = self.hud_title_font.render(letter, True, (20, 20, 20))
                surface.blit(label, label.get_rect(center=(cx, cy)))
                self.wall_sprites[wall_enum] = surface

    def draw(self, gs: Gamestate, selected_bot_id: int | None = None):
        self.screen.fill((28, 32, 40))
        self.draw_grid(gs.grid_walls)
        self.draw_bombs(gs.bombs)
        self.draw_fire(gs.flames_grid)
        self.draw_players(gs.players)
        self.draw_hud(gs, selected_bot_id)

        if gs.game_over:
            msg = (
                f"Player {gs.winner_id} Venceu! (R = Reset)"
                if gs.winner_id
                else "Empate! (R = Reset)"
            )
            text_surface = self.font.render(msg, True, "white", "black")
            rect = text_surface.get_rect(
                center=(self.grid_width // 2, self.grid_height // 2)
            )
            self.screen.blit(text_surface, rect)

        pygame.display.flip()

    def draw_bombs(self, bombs: list[Bomb]):
        for b in bombs:
            pos = self.pos(b.pos.x, b.pos.y)
            self.screen.blit(self.bomb_sprite, pos)

    def draw_grid(self, walls: list[list[Wall]]):
        for idy, row in enumerate(walls):
            for idx, wall_type in enumerate(row):
                pos = self.pos(idx, idy)
                self.screen.blit(self.wall_sprites[wall_type], pos)

    def draw_fire(self, fire_ticks: list[list[int]]):
        for idy, row in enumerate(fire_ticks):
            for idx, cf in enumerate(row):
                ## -1 means that the cell does not have fire.
                if cf == -1:
                    continue

                pos = self.pos(idx, idy)
                frame_number = abs(
                    (cf // EXPLOSION_SPRITES_PER_TICK) - EXPLOSION_SPRITES_NUMBER
                )
                frame_number = min(frame_number, 9)

                self.screen.blit(self.fire_sprites[frame_number], pos)

    def draw_players(self, players: list[Player]):
        for p in players:
            if not p.alive:
                continue
            px, py = self.pos(p.pos.x, p.pos.y)
            sprites = self.player_sprites.get(p.id, self.player_sprites[1])
            sprite = sprites[p.facing]
            self.screen.blit(sprite, (px, py))

            # Marcador P1, P2, P3, P4 sobre o jogador
            color = PLAYER_COLORS.get(p.id, (200, 200, 200))
            tag_text = self.tag_font.render(f"P{p.id}", True, (15, 15, 15))
            pad_x, pad_y = 4, 1
            pill = pygame.Rect(
                int(px + (self.scale - tag_text.get_width()) // 2 - pad_x),
                max(2, int(py - 4)),
                tag_text.get_width() + pad_x * 2,
                tag_text.get_height() + pad_y * 2,
            )
            pygame.draw.rect(self.screen, color, pill, border_radius=4)
            pygame.draw.rect(self.screen, (255, 255, 255), pill, 1, border_radius=4)
            self.screen.blit(tag_text, (pill.x + pad_x, pill.y + pad_y))

    def draw_hud(self, gs: Gamestate, selected_bot_id: int | None = None) -> None:
        """Desenha o painel lateral com tempo, Sudden Death e status de cada player."""
        if self.hud_width <= 0:
            return

        x0 = self.grid_width
        panel = pygame.Rect(x0, 0, self.hud_width, self.grid_height)
        pygame.draw.rect(self.screen, (28, 32, 40), panel)
        pygame.draw.line(
            self.screen, (70, 78, 92), (x0, 0), (x0, self.grid_height), 2
        )

        y = 14
        title = self.hud_title_font.render("DYNAMITEMAN", True, (245, 245, 245))
        self.screen.blit(title, (x0 + 14, y))
        y += 28

        # Relógio e Sudden Death
        elapsed_s = gs.current_tick // 60
        sd = gs.sudden_death
        if sd.enabled and sd.max_ticks > 0:
            max_s = sd.max_ticks // 60
            time_str = f"Tempo: {elapsed_s}s / {max_s}s"
        else:
            time_str = f"Tempo: {elapsed_s}s"
        self.screen.blit(
            self.hud_small_font.render(time_str, True, (200, 205, 215)), (x0 + 14, y)
        )
        y += 18

        if not sd.enabled:
            sd_text = "Sudden Death: OFF"
            sd_color = (140, 145, 160)
        elif gs.current_tick < sd.start_tick:
            rem_s = max(0, (sd.start_tick - gs.current_tick) // 60)
            sd_text = f"Sudden Death em: {rem_s}s"
            sd_color = (255, 205, 90)
        else:
            sd_text = f"SUDDEN DEATH! Anel {gs.sudden_death_ring + 1}"
            sd_color = (255, 85, 85)
        self.screen.blit(self.hud_font.render(sd_text, True, sd_color), (x0 + 14, y))
        y += 28

        # Cartões dos jogadores
        mode_colors = {
            "SURVIVE": (255, 185, 65),
            "BREAK_BOXES": (110, 225, 130),
            "COLLECT": (70, 220, 255),
            "ATTACK": (255, 95, 95),
        }

        for p in gs.players:
            mode = getattr(p.controller, "mode", None)
            card_h = 104 if mode is not None else 82
            card = pygame.Rect(x0 + 10, y, self.hud_width - 20, card_h)
            bg = (40, 46, 58) if p.alive else (34, 34, 38)
            border = PLAYER_COLORS.get(p.id, (160, 160, 160)) if p.alive else (80, 80, 88)
            pygame.draw.rect(self.screen, bg, card, border_radius=6)
            pygame.draw.rect(self.screen, border, card, 2, border_radius=6)

            status_txt = "VIVO" if p.alive else "MORTO"
            status_col = (90, 230, 130) if p.alive else (220, 80, 80)

            personality = getattr(p.controller, "personality", None)
            selected = personality is not None and selected_bot_id in (None, p.id)
            tag = f"P{p.id}{'*' if selected else ''}"
            if personality is not None:
                tag += f" · {personality.value}"
            header = self.hud_small_font.render(tag, True, border)
            status = self.hud_small_font.render(status_txt, True, status_col)
            self.screen.blit(header, (card.x + 10, card.y + 8))
            self.screen.blit(
                status, (card.right - status.get_width() - 10, card.y + 9)
            )

            line1 = f"Bombas: {p.active_bombs}/{p.bomb_capacity}   Fogo: {p.blast_radius}"
            line2 = f"Vel: +{p.speed_powerups} ({p.speed:.2f}x)"
            txt_col = (230, 234, 240) if p.alive else (130, 130, 140)
            self.screen.blit(
                self.hud_small_font.render(line1, True, txt_col),
                (card.x + 10, card.y + 32),
            )
            self.screen.blit(
                self.hud_small_font.render(line2, True, txt_col),
                (card.x + 10, card.y + 52),
            )

            if mode is not None:
                mode_name = getattr(mode, "name", str(mode))
                m_col = mode_colors.get(mode_name, (200, 200, 220)) if p.alive else (130, 130, 140)
                mode_surface = self.hud_font.render(f"Modo: {mode_name}", True, m_col)
                self.screen.blit(mode_surface, (card.x + 10, card.y + 74))

            y += card_h + 10

    def pos(self, x, y):
        return x * self.scale, y * self.scale

    def load_explosion_sprites(self):
        self.fire_sprites = []

        for n in range(1, EXPLOSION_SPRITES_NUMBER + 1):
            path = os.path.join(f"{EXPLOSION_SPRITE_PATH_BASE}{n}.png")
            self.fire_sprites.append(pygame.image.load(path))

    def load_player_sprites(self):
        self.player_sprites = {}

        for player_id in range(1, MAX_PLAYERS + 1):
            sprites: dict[Direction, pygame.Surface] = {}
            for d in [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]:
                path = os.path.join(f"{PLAYER_SPRITE_PATH_PREFIX}{player_id}{d}.png")
                if not os.path.exists(path):
                    path = os.path.join(f"{PLAYER_SPRITE_PATH_PREFIX}1{d}.png")
                sprites[d] = pygame.image.load(path)
            self.player_sprites[player_id] = sprites
