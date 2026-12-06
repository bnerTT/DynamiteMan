import sys

import pygame

from agents.inteligence.useCase.SearchInteligenteUseCase import SearchInteligenteUseCase
from core.entities.player import Player
from core.gateways.graphic import Graphic
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate
from core.vos.position import Position
from core.vos.walls import Wall
from core.controllers.human import Human, IdleController
from core.vos.action import Action
from core.commands.gamerules import update_gamestate

from agents.qlearning.qlearning import QLearningAgent


def main() -> None:
    pygame.init()
    gs = gen_gamestate()

    # INÍCIO DO TESTE DA FUNCAO QUE BUSCA PORWER UPS HIPOTÉTICOS
    search = SearchInteligenteUseCase()

    player = gs.players[0]

    tesouros = search.coleta(
        grid=gs.grid_walls,
        posicaoPersonagem=player.pos
    )

    print(tesouros)
    
    # FIM DO TESTE
    
    ge = Graphic(64, gs.width, gs.height)
    clock = pygame.time.Clock()



    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
                
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                gs = gen_gamestate()
                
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
    
    #INSERINDO POWERUPS HIPOTÉTICOS NAS POSIÇÕES (0,6), (2,4) E (6,2)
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
        (3, Position(0, 8), Direction.RIGHT, IdleController()),
        (4, Position(8, 8), Direction.LEFT, IdleController()),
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
