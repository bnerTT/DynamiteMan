import random

from agents.qlearning.qlearning import ACTIONS, QLearningAgent
from agents.qlearning.rl_utils import (
    can_plant_safely,
    compute_reward,
    count_boxes,
    encode_state,
    get_safe_actions,
    is_enemy_in_blast_line,
    nearest_enemy_info,
)
from agents.utils import (
    build_world_timeline,
    get_enemies,
    get_player,
    is_centered,
    is_in_danger,
    neighbors,
    player_cell,
    ticks_per_cell,
)
from core.commands.gamerules import BASE_SPEED, apply_starting_buffs, apply_tick
from core.commands.mapgen import generate_random_map
from core.entities.player import Player
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate, SuddenDeathConfig
from core.vos.position import Position
from core.vos.walls import Wall

MODEL_PATH = "agents/qtable.pkl"
EPISODES = 2000
MAX_TICKS_PER_EPISODE = 1800  # 30 segundos de jogo (a 60 ticks/s)

# Parâmetros de treino (permite treinar o Q-Learning em desvantagem contra bots bufados)
TRAINING_CONFIG: dict = {
    "random_map": True,
    "box_density": 0.55,
    "powerup_drop_rate": 0.35,
    "bot_buffs": {
        "extra_bombs": 0,   # Ex.: 1 ou 2 para dar mais bombas aos bots oponentes
        "extra_fire": 0,    # Ex.: 1 para dar maior alcance de explosão aos bots
        "extra_speed": 0,   # Ex.: 1 para deixar os bots mais rápidos que o Q-Learning
    },
    "sudden_death": {
        "enabled": False,
        "start_tick": 900,
        "max_ticks": MAX_TICKS_PER_EPISODE,
        "cell_interval_ticks": 10,
        "ring_pause_ticks": 60,
        "speedup_factor": 0.85,
    },
}


class RandomWalkBot(Controller):
    """Bot simples só para gerar oponentes dinâmicos durante o treino."""

    def __init__(self) -> None:
        self.current_dir = Action.IDLE

    def get_actions(self, state: Gamestate, player_id: int) -> list[Action]:
        me = get_player(state, player_id)
        if not me.alive:
            return [Action.IDLE]
        if not is_centered(me):
            return [self.current_dir]

        choices = [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT, Action.IDLE]
        self.current_dir = random.choice(choices)
        if random.random() < 0.04:
            return [self.current_dir, Action.BOMB]
        return [self.current_dir]


def make_training_gamestate(
    controllers: list[Controller],
    bot_buffs: dict[str, int] | None = None,
    powerup_drop_rate: float = 0.35,
    random_map: bool = True,
    box_density: float = 0.55,
    sudden_death: SuddenDeathConfig | None = None,
) -> Gamestate:
    width, height = 9, 9
    grid_walls = generate_random_map(
        width=width,
        height=height,
        box_density=box_density,
        seed=None if random_map else 42,
    )
    flames_grid = [[-1 for _ in range(width)] for _ in range(height)]

    starts = [
        (1, Position(0, 0), Direction.RIGHT),
        (2, Position(width - 1, 0), Direction.LEFT),
        (3, Position(0, height - 1), Direction.RIGHT),
        (4, Position(width - 1, height - 1), Direction.LEFT),
    ]
    players: list[Player] = []
    for (pid, pos, facing), ctrl in zip(starts, controllers):
        p = Player()
        p.id = pid
        p.pos = pos
        p.facing = facing
        p.alive = True
        p.speed = BASE_SPEED
        p.bomb_capacity = 1
        p.active_bombs = 0
        p.blast_radius = 2
        p.speed_powerups = 0
        p.controller = ctrl

        # Aplica buffs nos bots oponentes (pid != 1) para treinar o Q-Learning em desvantagem
        if pid != 1 and bot_buffs:
            apply_starting_buffs(p, **bot_buffs)

        players.append(p)

    return Gamestate(
        width=width,
        height=height,
        grid_walls=grid_walls,
        flames_grid=flames_grid,
        players=players,
        powerup_drop_rate=powerup_drop_rate,
        sudden_death=sudden_death if sudden_death is not None else SuddenDeathConfig(),
    )


def train(
    episodes: int = EPISODES,
    save_path: str = MODEL_PATH,
    config: dict | None = None,
) -> None:
    cfg = config if config is not None else TRAINING_CONFIG
    sd_cfg = SuddenDeathConfig(**cfg.get("sudden_death", {}))
    agent = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=1.0, training=True)
    wins = 0
    total_reward_window = 0.0

    for ep in range(1, episodes + 1):
        bots = [RandomWalkBot(), RandomWalkBot(), RandomWalkBot()]
        gs = make_training_gamestate(
            [agent, *bots],
            bot_buffs=cfg.get("bot_buffs"),
            powerup_drop_rate=cfg.get("powerup_drop_rate", 0.35),
            random_map=cfg.get("random_map", True),
            box_density=cfg.get("box_density", 0.55),
            sudden_death=sd_cfg,
        )
        me = get_player(gs, 1)
        ep_reward = 0.0

        # Reaproveita timeline, estado e ações seguras entre macro-passos consecutivos
        timeline = build_world_timeline(gs)
        plant_ok = can_plant_safely(gs, me)
        state_key = encode_state(gs, 1, timeline=timeline, can_bomb=plant_ok)
        allowed = get_safe_actions(gs, 1, timeline=timeline, can_bomb=plant_ok)

        while not gs.game_over and me.alive and gs.current_tick < MAX_TICKS_PER_EPISODE:
            # 1. Captura métricas antes da ação
            cx, cy = player_cell(me)
            prev_in_danger = is_in_danger(me, timeline)
            prev_boxes = count_boxes(gs)
            prev_enemies = len(get_enemies(gs, 1))
            _, prev_enemy_dist = nearest_enemy_info(cx, cy, gs, 1)
            prev_enemy_in_blast = is_enemy_in_blast_line(gs, cx, cy, 1)
            prev_near_box = any(
                gs.grid_walls[ny][nx] == Wall.BOX
                for nx, ny in neighbors(gs, (cx, cy))
            )

            # 2. Escolhe a macro-ação entre as ações seguras da develop
            action_idx = agent.choose_action_index(state_key, allowed_actions=allowed)
            chosen = ACTIONS[action_idx]

            # 3. Executa a macro-ação pelo tempo de 1 célula (10 ticks)
            step_ticks = ticks_per_cell(me)
            for t in range(step_ticks):
                if gs.game_over or not me.alive:
                    break

                actions_map: dict[int, list[Action]] = {}
                for p in gs.players:
                    if not p.alive:
                        continue
                    if p.id == 1:
                        if chosen == Action.BOMB:
                            actions_map[1] = [Action.BOMB] if t == 0 else [Action.IDLE]
                        else:
                            actions_map[1] = [chosen]
                    else:
                        actions_map[p.id] = p.controller.get_actions(gs, p.id)

                apply_tick(gs, actions_map)

            # 4. Calcula próximo estado, recompensa e atualiza Q-Table
            done = gs.game_over or not me.alive
            next_timeline = build_world_timeline(gs)
            reward = compute_reward(
                prev_in_danger=prev_in_danger,
                prev_boxes=prev_boxes,
                prev_enemies=prev_enemies,
                prev_enemy_dist=prev_enemy_dist,
                prev_enemy_in_blast=prev_enemy_in_blast,
                prev_near_box=prev_near_box,
                chosen_action=chosen,
                gs=gs,
                player_id=1,
                timeline=next_timeline,
            )

            if done:
                next_state_key = state_key
                next_allowed: list[Action] | None = None
                next_plant_ok = False
            else:
                next_plant_ok = can_plant_safely(gs, me)
                next_state_key = encode_state(
                    gs, 1, timeline=next_timeline, can_bomb=next_plant_ok
                )
                next_allowed = get_safe_actions(
                    gs, 1, timeline=next_timeline, can_bomb=next_plant_ok
                )

            agent.learn(
                state_key,
                action_idx,
                reward,
                next_state_key,
                done,
                next_allowed_actions=next_allowed,
            )
            ep_reward += reward

            timeline = next_timeline
            state_key = next_state_key
            allowed = next_allowed if next_allowed is not None else []
            plant_ok = next_plant_ok

        if gs.game_over and gs.winner_id == 1:
            wins += 1
        total_reward_window += ep_reward

        # Decai exploração gradualmente até 5%
        agent.epsilon = max(0.05, agent.epsilon * 0.998)

        if ep % 100 == 0:
            avg_r = total_reward_window / 100
            print(
                f"Ep {ep:4d}/{episodes} | Vitórias (100 ep): {wins:2d} | "
                f"Reward médio: {avg_r:6.2f} | Epsilon: {agent.epsilon:.3f} | "
                f"Estados: {len(agent.q_table)}"
            )
            wins = 0
            total_reward_window = 0.0

    agent.save(save_path)
    print(f"Modelo salvo em {save_path}!")


if __name__ == "__main__":
    train()
