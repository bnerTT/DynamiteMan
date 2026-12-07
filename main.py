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

# Mapa simples de configuração do agente determinístico (edite livremente!)
DETERMINISTIC_CONFIG: dict = {
    "fsm": {
        "coward_enemy_distance": 2,
        "min_safe_moves": 2,
        "blast_radius": 2,
        "enable_collect": True,
    },
    "survive": {
        "max_distance": 4,
        "enemy_distance": 3.0,
        "enemy_distance_cap": 6,
        "free_neighbor": 4.0,
        "dead_end_penalty": 8.0,
        "enemy_line_penalty": 3.0,
        "bomb_line_penalty": 4.0,
        "travel_cost": 0.8,
        "stay_bonus": 1.5,
        "target_hysteresis_bonus": 2.0,
    },
    "break_boxes": {
        "max_distance": None,
        "box_hit": 10.0,
        "travel_cost": 2.0,
        "free_neighbor": 1.5,
        "enemy_too_close_penalty": 6.0,
        "enemy_safe_distance": 2,
        "target_hysteresis_bonus": 2.0,
    },
    "collect": {
        "max_distance": None,
        "base_reward": 20.0,
        "travel_cost": 2.0,
        "free_neighbor": 1.0,
        "enemy_closer_penalty": 10.0,
        "target_hysteresis_bonus": 2.5,
    },
    "path": {
        "enemy_adjacent": 25.0,
        "enemy_near": 10.0,
        "future_danger": 15.0,
        "dead_end": 6.0,
    },
}

# Perfis prontos para alternar em runtime durante a apresentação (teclas 1, 2, 3)
DETERMINISTIC_PRESETS: dict[int, tuple[str, dict]] = {
    pygame.K_1: ("Equilibrado", DETERMINISTIC_CONFIG),
    pygame.K_2: (
        "Ultra Covarde",
        {
            "fsm": {"coward_enemy_distance": 4, "min_safe_moves": 2},
            "survive": {
                "max_distance": 5,
                "enemy_distance": 6.0,
                "dead_end_penalty": 15.0,
                "enemy_line_penalty": 6.0,
            },
            "path": {"enemy_adjacent": 40.0, "enemy_near": 20.0},
        },
    ),
    pygame.K_3: (
        "Destruidor de Caixas",
        {
            "fsm": {"coward_enemy_distance": 1, "min_safe_moves": 1},
            "break_boxes": {
                "max_distance": None,
                "box_hit": 20.0,
                "travel_cost": 1.0,
                "enemy_too_close_penalty": 2.0,
            },
            "survive": {"max_distance": 3, "enemy_distance": 2.0},
        },
    ),
}


def _apply_preset_to_deterministic_agents(gs: Gamestate, name: str, cfg: dict) -> None:
    for p in gs.players:
        if isinstance(p.controller, DeterministicAgent):
            p.controller.update_config(cfg)
            print(f"[Player {p.id}] Perfil aplicado em runtime: {name}")


def _print_deterministic_status(gs: Gamestate) -> None:
    for p in gs.players:
        if isinstance(p.controller, DeterministicAgent):
            c = p.controller
            print(
                f"[Player {p.id}] mode={c.mode.name} target={c.current_target} "
                f"fsm={c.fsm} survive={c.survive_weights} break_boxes={c.break_boxes_weights}"
            )


def main() -> None:
    pygame.init()
    gs = gen_gamestate()
    ge = Graphic(64, gs.width, gs.height)
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    gs = gen_gamestate()
                elif event.key in DETERMINISTIC_PRESETS:
                    name, preset_cfg = DETERMINISTIC_PRESETS[event.key]
                    _apply_preset_to_deterministic_agents(gs, name, preset_cfg)
                elif event.key == pygame.K_p:
                    _print_deterministic_status(gs)

        if not gs.game_over:
            update_gamestate(gs)

        ge.draw(gs)
        clock.tick(60)


def gen_gamestate() -> Gamestate:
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
        players=gen_players(width, height),
        powerup_drop_rate=GAME_CONFIG["powerup_drop_rate"],
        sudden_death=sudden_death,
    )


def gen_players(width: int = 9, height: int = 9) -> list[Player]:
    starts = [
        #(1, Position(0, 0), Direction.RIGHT, Human()),
        (1, Position(0, 0), Direction.RIGHT, QLearningAgent.load(path="agents/qtable_assassino.pkl", training=False)),
        (2, Position(width - 1, 0), Direction.LEFT, QLearningAgent.load(path="agents/qtable_pirotecnico.pkl", training=False)),
        (3, Position(0, height - 1), Direction.RIGHT, DeterministicAgent(config=DETERMINISTIC_CONFIG)),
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
