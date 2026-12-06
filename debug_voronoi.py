import argparse
import glob
import os
import sys

import pygame

from agents.qlearning.qlearning import QLearningAgent
from agents.qlearning.voronoi import (
    CORNERED_THRESHOLD,
    VoronoiResult,
    compute_voronoi,
    is_cornered,
)
from core.commands.gamerules import MOVE_DELTAS, update_gamestate
from core.gateways.graphic import Graphic
from core.vos.action import Action
from core.vos.gamestate import Gamestate
from main import gen_gamestate

DEFAULT_QTABLE = "agents/qtable.pkl"

PLAYER_COLORS: dict[int, tuple[int, int, int]] = {
    1: (46, 204, 113),   # P1: Verde
    2: (52, 152, 219),   # P2: Azul
    3: (241, 196, 15),   # P3: Amarelo
    4: (155, 89, 182),   # P4: Roxo
}


def discover_qtables(current_path: str) -> list[str]:
    """Lista todos os arquivos .pkl encontrados em agents/ (incluindo o atual)."""
    found = sorted(
        os.path.normpath(p)
        for p in glob.glob(os.path.join("agents", "**", "*.pkl"), recursive=True)
    )
    norm_current = os.path.normpath(current_path)
    if os.path.exists(norm_current) and norm_current not in found:
        found.insert(0, norm_current)
    return found


def build_session_gamestate(qtable_path: str, use_voronoi: bool) -> Gamestate:
    """Reaproveita o mapa e controllers de main.py (mantendo P3 Determinístico), injetando Q-Table e Voronoi nos agentes Q-Learning."""
    gs = gen_gamestate()
    for p in gs.players:
        if not isinstance(p.controller, QLearningAgent):
            continue
        p.controller = QLearningAgent.load(
            path=qtable_path,
            training=False,
            use_voronoi=use_voronoi,
        )
    return gs


def toggle_agents_voronoi(gs: Gamestate, enabled: bool) -> None:
    for p in gs.players:
        if isinstance(p.controller, QLearningAgent):
            p.controller.set_voronoi(enabled)


def reload_agents_qtable(gs: Gamestate, qtable_path: str) -> None:
    for p in gs.players:
        if isinstance(p.controller, QLearningAgent):
            p.controller.reload_qtable(qtable_path)


class VoronoiDebugGraphic(Graphic):
    """Subclasse de Graphic para visualizar territórios e comandos ao vivo sem alterar graphic.py."""

    def __init__(
        self,
        scale: int,
        rows: int,
        colums: int,
        show_voronoi: bool = True,
        ai_voronoi_enabled: bool = True,
        qtable_path: str = DEFAULT_QTABLE,
    ) -> None:
        super().__init__(scale, rows, colums)
        pygame.display.set_caption(
            "DynamiteMan — Voronoi & Q-Learning ([B] Voronoi IA | [V] Mapa | [Q] QTable | [R] Reset)"
        )
        self.show_voronoi = show_voronoi
        self.ai_voronoi_enabled = ai_voronoi_enabled
        self.qtable_path = qtable_path
        self.hud_font = pygame.font.SysFont("Consolas", 13, bold=True)
        self.tag_font = pygame.font.SysFont("Arial", 13, bold=True)
        self._tile_overlays: dict[int, pygame.Surface] = {}
        for pid, rgb in PLAYER_COLORS.items():
            surf = pygame.Surface((scale, scale), pygame.SRCALPHA)
            surf.fill((*rgb, 80))
            self._tile_overlays[pid] = surf

        frontier = pygame.Surface((scale, scale), pygame.SRCALPHA)
        frontier.fill((255, 255, 255, 45))
        pygame.draw.circle(frontier, (255, 255, 255, 160), (scale // 2, scale // 2), 4)
        self._tile_overlays[0] = frontier

    def draw(self, gs: Gamestate) -> None:
        voronoi = compute_voronoi(gs)

        self.screen.fill("green")
        self.draw_grid(gs.grid_walls)
        if self.show_voronoi:
            self._draw_voronoi_overlay(voronoi)
        self.draw_bombs(gs.bombs)
        self.draw_fire(gs.flames_grid)
        self.draw_players(gs.players)
        self._draw_player_indicators(gs, voronoi)
        self._draw_hud(gs, voronoi)

        if gs.game_over:
            msg = (
                f"Player {gs.winner_id} Venceu! (R = Reset)"
                if gs.winner_id
                else "Empate! (R = Reset)"
            )
            text_surface = self.font.render(msg, True, "white", "black")
            rect = text_surface.get_rect(
                center=(self.screen.get_width() // 2, self.screen.get_height() // 2)
            )
            self.screen.blit(text_surface, rect)

        pygame.display.flip()

    def _draw_voronoi_overlay(self, voronoi: VoronoiResult) -> None:
        for (x, y), owner in voronoi.owners.items():
            overlay = self._tile_overlays.get(owner)
            if overlay is not None:
                self.screen.blit(overlay, self.pos(x, y))

    def _draw_arrow(
        self,
        center: tuple[int, int],
        action: Action,
        color: tuple[int, int, int],
    ) -> None:
        if action not in MOVE_DELTAS:
            return
        dx, dy, _ = MOVE_DELTAS[action]
        cx, cy = center
        length = int(self.scale * 0.48)
        ex, ey = cx + dx * length, cy + dy * length
        pygame.draw.line(self.screen, color, (cx, cy), (ex, ey), 4)
        head = 8
        px, py = -dy * head, dx * head
        bx, by = ex - dx * head, ey - dy * head
        pygame.draw.polygon(
            self.screen,
            color,
            [(ex, ey), (bx + px, by + py), (bx - px, by - py)],
        )

    def _draw_player_indicators(self, gs: Gamestate, voronoi: VoronoiResult) -> None:
        pulse = (gs.current_tick // 6) % 2 == 0

        for p in gs.players:
            if not p.alive:
                continue

            px, py = self.pos(p.pos.x, p.pos.y)
            rect = pygame.Rect(int(px), int(py), self.scale, self.scale)
            area = voronoi.areas.get(p.id, 0)
            rgb = PLAYER_COLORS.get(p.id, (255, 255, 255))

            ctrl = p.controller
            voronoi_triggered = isinstance(ctrl, QLearningAgent) and ctrl.voronoi_active
            cornered = self.ai_voronoi_enabled and is_cornered(
                voronoi, p.id, threshold=CORNERED_THRESHOLD
            )

            # Badge de ID e área Voronoi no canto inferior do boneco
            badge_surf = self.tag_font.render(f"P{p.id}:{area}", True, "white", (20, 20, 20))
            self.screen.blit(badge_surf, (rect.left + 2, rect.bottom - badge_surf.get_height() - 2))

            if voronoi_triggered:
                assert isinstance(ctrl, QLearningAgent)
                border_color = (255, 50, 50) if pulse else (255, 215, 0)
                pygame.draw.rect(self.screen, border_color, rect, width=4)

                label = ctrl.voronoi_reason or "VORONOI!"
                tag = self.tag_font.render(f" {label} ", True, "white", (200, 30, 30))
                tag_x = max(2, min(self.screen.get_width() - tag.get_width() - 2, rect.centerx - tag.get_width() // 2))
                tag_y = max(28, rect.top - tag.get_height() - 2)
                self.screen.blit(tag, (tag_x, tag_y))

                if ctrl.voronoi_target_action is not None:
                    self._draw_arrow(rect.center, ctrl.voronoi_target_action, (255, 230, 0))
            elif cornered:
                pygame.draw.rect(self.screen, (255, 140, 0), rect, width=3)
                tag = self.tag_font.render(" CERCO ", True, "black", (255, 165, 0))
                tag_x = max(2, min(self.screen.get_width() - tag.get_width() - 2, rect.centerx - tag.get_width() // 2))
                tag_y = max(28, rect.top - tag.get_height() - 2)
                self.screen.blit(tag, (tag_x, tag_y))
            else:
                pygame.draw.rect(self.screen, rgb, rect, width=1)

    def _draw_hud(self, gs: Gamestate, voronoi: VoronoiResult) -> None:
        w, h = self.screen.get_width(), self.screen.get_height()

        # Barra superior: áreas por jogador + status do Voronoi na IA
        top_h = 24
        top_bg = pygame.Surface((w, top_h), pygame.SRCALPHA)
        top_bg.fill((15, 15, 20, 200))
        self.screen.blit(top_bg, (0, 0))

        x_cursor = 8
        for p in gs.players:
            rgb = PLAYER_COLORS.get(p.id, (255, 255, 255))
            if not p.alive:
                text = f"P{p.id}:X"
                color: tuple[int, int, int] = (120, 120, 120)
            else:
                area = voronoi.areas.get(p.id, 0)
                ctrl = p.controller
                active = isinstance(ctrl, QLearningAgent) and ctrl.voronoi_active
                suffix = "!" if active else ""
                text = f"P{p.id}:{area:2d}{suffix}"
                color = (255, 70, 70) if active else rgb

            surf = self.hud_font.render(text, True, color)
            self.screen.blit(surf, (x_cursor, 5))
            x_cursor += surf.get_width() + 12

        ai_txt = f"Voronoi IA: {'ON' if self.ai_voronoi_enabled else 'OFF'}"
        ai_col = (80, 240, 120) if self.ai_voronoi_enabled else (255, 100, 100)
        ai_surf = self.hud_font.render(ai_txt, True, ai_col)
        self.screen.blit(ai_surf, (w - ai_surf.get_width() - 8, 5))

        # Barra inferior: tabela Q ativa e teclas de comando
        bot_h = 22
        bot_bg = pygame.Surface((w, bot_h), pygame.SRCALPHA)
        bot_bg.fill((15, 15, 20, 200))
        self.screen.blit(bot_bg, (0, h - bot_h))

        qname = os.path.basename(self.qtable_path)
        info = f"QTable: {qname}  |  [B] IA Voronoi  [V] Mapa  [Q] Trocar .pkl  [R] Reset"
        info_surf = self.hud_font.render(info, True, (220, 220, 220))
        self.screen.blit(info_surf, (8, h - bot_h + 4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa o DynamiteMan com visualizador de Voronoi e seleção de Q-Table."
    )
    parser.add_argument(
        "-q",
        "--qtable",
        type=str,
        default=DEFAULT_QTABLE,
        help="Caminho do arquivo .pkl da Q-Table a carregar nos bots",
    )
    parser.add_argument(
        "--voronoi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa (--voronoi) ou desativa (--no-voronoi) o algoritmo de Voronoi nos bots",
    )
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mostra (--overlay) ou oculta (--no-overlay) o mapa colorido de Voronoi no chão",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qtable_path = os.path.normpath(args.qtable)
    use_voronoi = args.voronoi

    pygame.init()
    gs = build_session_gamestate(qtable_path, use_voronoi=use_voronoi)
    ge = VoronoiDebugGraphic(
        64,
        gs.width,
        gs.height,
        show_voronoi=args.overlay,
        ai_voronoi_enabled=use_voronoi,
        qtable_path=qtable_path,
    )
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    gs = build_session_gamestate(qtable_path, use_voronoi=use_voronoi)
                elif event.key == pygame.K_v:
                    ge.show_voronoi = not ge.show_voronoi
                elif event.key == pygame.K_b:
                    use_voronoi = not use_voronoi
                    toggle_agents_voronoi(gs, use_voronoi)
                    ge.ai_voronoi_enabled = use_voronoi
                    print(f"[CMD] Voronoi na IA: {'ATIVADO' if use_voronoi else 'DESATIVADO'}", flush=True)
                elif event.key == pygame.K_q:
                    tables = discover_qtables(qtable_path)
                    if len(tables) > 1:
                        idx = tables.index(qtable_path) if qtable_path in tables else -1
                        qtable_path = tables[(idx + 1) % len(tables)]
                        reload_agents_qtable(gs, qtable_path)
                        ge.qtable_path = qtable_path
                        print(f"[CMD] Q-Table trocada para: {qtable_path}", flush=True)
                    else:
                        print(f"[CMD] Apenas 1 Q-Table encontrada em agents/: {qtable_path}", flush=True)

        if not gs.game_over:
            update_gamestate(gs)

        ge.draw(gs)
        clock.tick(60)


if __name__ == "__main__":
    main()
