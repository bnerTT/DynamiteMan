import sys

import pygame

from core.entities.player import Player
from core.gateways.graphic import Graphic
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall
from core.controllers.human import Human, IdleController
from core.vos.action import Action
from core.commands.gamerules import update_gamestate

from agents.deterministic import DeterministicAgent
from agents.qlearning.qlearning import QLearningAgent

# Mapa simples de configuração do agente determinístico (edite livremente!)
DETERMINISTIC_CONFIG: dict = {
    "fsm": {
        "coward_enemy_distance": 2,
        "min_safe_moves": 2,
        "blast_radius": 2,
        "enable_collect": True,
        "enable_attack": False,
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

EUPHORIC_CONFIG: dict = {
    "fsm": {
        "enable_attack": True,
        "enable_collect": False,
        "min_safe_moves": 2,
    },
}

# Perfis prontos para alternar em runtime durante a apresentação (teclas 1, 2, 3, 4)
DETERMINISTIC_PRESETS: dict[int, tuple[str, dict]] = {
    pygame.K_1: ("Equilibrado", DETERMINISTIC_CONFIG),
    pygame.K_2: (
        "Ultra Covarde",
        {
            "fsm": {"coward_enemy_distance": 4, "min_safe_moves": 2, "enable_attack": False, "enable_collect": True},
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
            "fsm": {"coward_enemy_distance": 1, "min_safe_moves": 1, "enable_attack": False, "enable_collect": True},
            "break_boxes": {
                "max_distance": None,
                "box_hit": 20.0,
                "travel_cost": 1.0,
                "enemy_too_close_penalty": 2.0,
            },
            "survive": {"max_distance": 3, "enemy_distance": 2.0},
        },
    ),
    pygame.K_4: ("Eufórico", EUPHORIC_CONFIG),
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
    width = 9
    height = 9
    grid_walls = [
        [
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.BOX,
            Wall.CONCRETE,
            Wall.BOX,
            Wall.CONCRETE,
            Wall.BOX,
            Wall.CONCRETE,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.BOX,
            Wall.BOX,
            Wall.BOX,
            Wall.BOX,
            Wall.BOX,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.BOX,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.BOX,
            Wall.CONCRETE,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
            Wall.CONCRETE,
            Wall.EMPTY,
        ],
        [
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
            Wall.EMPTY,
        ],
    ]
    grid_walls[0][6] = Wall.POWERUP_HIP_O1
    grid_walls[2][4] = Wall.POWERUP_HIP_O2
    grid_walls[6][2] = Wall.POWERUP_HIP_O3

    flames_grid = [
        [-1 for _ in range(width)]
        for _ in range(height)
    ]
    

    return Gamestate(
        width=width,
        height=height,
        grid_walls=grid_walls,
        flames_grid=flames_grid,
        players=gen_players(),
    )


def gen_players() -> list[Player]:
    starts = [
        (1, Position(0, 0), Direction.RIGHT, Human()),
        (2, Position(8, 0), Direction.LEFT, QLearningAgent.load(path="agents/qtable.pkl", training=False)),
        (3, Position(0, 8), Direction.RIGHT, DeterministicAgent(config=EUPHORIC_CONFIG)),
        (4, Position(8, 8), Direction.LEFT, QLearningAgent.load(path="agents/qtable.pkl", training=False)),
    ]
    
    players = []
    
    for player_id, pos, facing, controller in starts:
        player = Player()
        player.id = player_id
        player.pos = pos
        player.facing = facing
        player.alive = True
        player.speed = 1
        player.bomb_capacity = 1
        player.active_bombs = 0
        player.controller = controller
        players.append(player)

   
    
    return players


if __name__ == "__main__":
    main()
