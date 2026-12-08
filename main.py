import sys

import pygame

from core.commands.gamerules import BASE_SPEED, apply_starting_buffs, update_gamestate
from core.commands.mapgen import generate_random_map
from core.controllers.human import Human, IdleController
from core.entities.player import Player
from core.gateways.graphic import Graphic
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate, SuddenDeathConfig
from core.vos.position import Position
from core.vos.walls import Wall

from agents.deterministic import DeterministicAgent
from agents.deterministic.personalities import BotPersonality, DETERMINISTIC_CONFIG
from agents.qlearning.qlearning import QLearningAgent

# Configurações gerais da partida (mapa randomizado, drops, Sudden Death e buffs iniciais)
GAME_CONFIG: dict = {
    "width": 9,
    "height": 9,
    "random_map": True,
    "box_density": 0.6,
    "map_seed": None,           # Defina um int para repetir sempre o mesmo mapa
    "powerup_drop_rate": 0.4,   # Chance (0.0 a 1.0) de uma caixa quebrada dropar power-up
    "sudden_death": {
        "enabled": True,
        "start_tick": 60 * 45,          # 45s (60 FPS) até começar o Sudden Death
        "max_ticks": 60 * 120,          # 120s duração máxima da partida
        "cell_interval_ticks": 12,      # Velocidade de queda de cada bloco dentro do anel
        "ring_pause_ticks": 90,         # Pausa após fechar um anel/frame (2 linhas + 2 colunas)
        "speedup_factor": 0.85,         # Acelera a cada novo anel (< 1.0 = mais rápido)
        "min_cell_interval_ticks": 3,   # Piso mínimo de ticks por bloco
    },
    # Power-ups iniciais por player_id (útil para testar desvantagem / equilíbrio)
    "player_starting_buffs": {
        1: {"extra_bombs": 0, "extra_fire": 0, "extra_speed": 0},
        2: {"extra_bombs": 0, "extra_fire": 0, "extra_speed": 0},
        3: {"extra_bombs": 0, "extra_fire": 0, "extra_speed": 0},
        4: {"extra_bombs": 0, "extra_fire": 0, "extra_speed": 0},
    },
}

# Teclas 1–4 escolhem a personalidade; F1 seleciona todos, F2–F4 um bot.
DETERMINISTIC_PRESETS: dict[int, BotPersonality] = {
    pygame.K_1: BotPersonality.BALANCED,
    pygame.K_2: BotPersonality.COWARD,
    pygame.K_3: BotPersonality.BOX_BREAKER,
    pygame.K_4: BotPersonality.EUPHORIC,
}
BOT_SELECTION_KEYS: dict[int, int | None] = {
    pygame.K_F1: None,
    pygame.K_F2: 2,
    pygame.K_F3: 3,
    pygame.K_F4: 4,
}

# Personalidade inicial individual para agentes determinísticos; altere livremente.
BOT_PERSONALITIES: dict[int, BotPersonality] = {
    2: BotPersonality.EUPHORIC,
    3: BotPersonality.EUPHORIC,
    4: BotPersonality.EUPHORIC,
}


def _apply_personality(
    gs: Gamestate,
    personality: BotPersonality,
    selected_bot_id: int | None = None,
) -> None:
    for p in gs.players:
        if isinstance(p.controller, DeterministicAgent) and (
            selected_bot_id is None or p.id == selected_bot_id
        ):
            p.controller.set_personality(personality)
            print(f"[Player {p.id}] Personalidade: {personality.value}")


def _current_personalities(gs: Gamestate) -> dict[int, BotPersonality]:
    return {
        p.id: p.controller.personality
        for p in gs.players
        if isinstance(p.controller, DeterministicAgent)
        and p.controller.personality is not None
    }


def _print_deterministic_status(gs: Gamestate) -> None:
    for p in gs.players:
        if isinstance(p.controller, DeterministicAgent):
            c = p.controller
            print(
                f"[Player {p.id}] personality={c.personality} mode={c.mode.name} target={c.current_target} "
                f"fsm={c.fsm} survive={c.survive_weights} break_boxes={c.break_boxes_weights}"
            )


def main() -> None:
    pygame.init()
    gs = gen_gamestate()
    ge = Graphic(64, gs.width, gs.height)
    clock = pygame.time.Clock()
    selected_bot_id = None

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    gs = gen_gamestate(_current_personalities(gs))
                elif event.key in BOT_SELECTION_KEYS:
                    selected_bot_id = BOT_SELECTION_KEYS[event.key]
                elif event.key in DETERMINISTIC_PRESETS:
                    _apply_personality(gs, DETERMINISTIC_PRESETS[event.key], selected_bot_id)
                elif event.key == pygame.K_p:
                    _print_deterministic_status(gs)

        if not gs.game_over:
            update_gamestate(gs)

        ge.draw(gs, selected_bot_id=selected_bot_id)
        clock.tick(60)


def gen_gamestate(personalities: dict[int, BotPersonality] | None = None) -> Gamestate:
    width = GAME_CONFIG["width"]
    height = GAME_CONFIG["height"]

    if GAME_CONFIG["random_map"]:
        grid_walls = generate_random_map(
            width=width,
            height=height,
            box_density=GAME_CONFIG["box_density"],
            seed=GAME_CONFIG["map_seed"],
        )
    else:
        grid_walls = generate_random_map(
            width=width,
            height=height,
            box_density=GAME_CONFIG["box_density"],
            seed=42,
        )

    flames_grid = [[-1 for _ in range(width)] for _ in range(height)]
    sudden_death = SuddenDeathConfig(**GAME_CONFIG["sudden_death"])

    return Gamestate(
        width=width,
        height=height,
        grid_walls=grid_walls,
        flames_grid=flames_grid,
        players=gen_players(width, height, personalities),
        powerup_drop_rate=GAME_CONFIG["powerup_drop_rate"],
        sudden_death=sudden_death,
    )


def gen_players(
    width: int = 9,
    height: int = 9,
    personalities: dict[int, BotPersonality] | None = None,
) -> list[Player]:
    profiles = {**BOT_PERSONALITIES, **(personalities or {})}
    starts = [
        #(1, Position(0, 0), Direction.RIGHT, Human()),
        (1, Position(0, 0), Direction.RIGHT, QLearningAgent.load(path="agents/qtable_assassino.pkl", training=False)),
        (2, Position(width - 1, 0), Direction.LEFT, QLearningAgent.load(path="agents/qtable_pirotecnico.pkl", training=False)),
        (3, Position(0, height - 1), Direction.RIGHT, DeterministicAgent(personality=profiles[3])),
        (4, Position(width - 1, height - 1), Direction.LEFT, QLearningAgent.load(path="agents/qtable.pkl", training=False)),
    ]

    buffs_by_player = GAME_CONFIG.get("player_starting_buffs", {})
    players: list[Player] = []

    for player_id, pos, facing, controller in starts:
        player = Player()
        player.id = player_id
        player.pos = pos
        player.facing = facing
        player.alive = True
        player.speed = BASE_SPEED
        player.bomb_capacity = 1
        player.active_bombs = 0
        player.blast_radius = 2
        player.speed_powerups = 0
        player.controller = controller

        buffs = buffs_by_player.get(player_id)
        if buffs:
            apply_starting_buffs(player, **buffs)

        players.append(player)

    return players


if __name__ == "__main__":
    main()
