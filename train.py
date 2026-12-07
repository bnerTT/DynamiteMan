import argparse
import os
import random

from agents.qlearning.qlearning import ACTIONS, QLearningAgent
from agents.qlearning.rl_utils import (
    DEFAULT_REWARD_PROFILE,
    REWARD_PROFILES,
    can_plant_safely,
    compute_reward,
    count_boxes,
    encode_state,
    get_reward_profile,
    get_safe_actions,
    is_enemy_in_blast_line,
    nearest_enemy_info,
)
from agents.qlearning.voronoi import compute_voronoi, min_enemy_area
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
from core.commands.gamerules import BASE_SPEED, apply_starting_buffs, apply_tick, is_walkable
from core.commands.mapgen import generate_random_map
from core.entities.player import Player
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate, SuddenDeathConfig
from core.vos.position import Position
from core.vos.walls import Wall

MODEL_PATH = "agents/qtable.pkl"
EPISODES = 5000
MAX_TICKS_PER_EPISODE = 1200  # 20 segundos de jogo (a 60 ticks/s)

# Parâmetros de treino (permite treinar o Q-Learning em desvantagem contra bots bufados)
TRAINING_CONFIG: dict = {
    "reward_profile": DEFAULT_REWARD_PROFILE,  # padrao | assassino | pacifista | minerador | estrategista | pirotecnico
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
    """Oponente que circula pelo mapa sem se suicidar, forçando o agente a caçá-lo."""

    def __init__(self) -> None:
        self.current_dir = Action.IDLE

    def get_actions(self, state: Gamestate, player_id: int) -> list[Action]:
        me = get_player(state, player_id)
        if not me.alive:
            return [Action.IDLE]
        if not is_centered(me):
            return [self.current_dir]

        cx, cy = player_cell(me)
        dir_map = [
            (Action.UP, 0, -1),
            (Action.DOWN, 0, 1),
            (Action.LEFT, -1, 0),
            (Action.RIGHT, 1, 0),
        ]
        walkable = [
            act
            for act, dx, dy in dir_map
            if is_walkable(state, cx + dx, cy + dy, me)
        ]
        self.current_dir = random.choice(walkable) if walkable else Action.IDLE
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
    use_voronoi: bool = True,
    alpha: float = 0.15,
    gamma: float = 0.92,
    max_ticks: int = MAX_TICKS_PER_EPISODE,
    load_path: str | None = None,
    config: dict | None = None,
    reward_profile: str | dict[str, float] | None = None,
) -> None:
    cfg = config if config is not None else TRAINING_CONFIG
    sd_cfg = SuddenDeathConfig(**cfg.get("sudden_death", {}))
    active_profile = (
        reward_profile
        if reward_profile is not None
        else cfg.get("reward_profile", DEFAULT_REWARD_PROFILE)
    )
    reward_weights = get_reward_profile(active_profile)
    profile_label = active_profile if isinstance(active_profile, str) else "custom"

    if load_path and os.path.exists(load_path):
        agent = QLearningAgent.load(load_path, training=True, use_voronoi=use_voronoi)
        agent.alpha = alpha
        agent.gamma = gamma
        agent.epsilon = 0.4
        print(
            f"Continuando treino a partir de {load_path} ({len(agent.q_table)} estados) | "
            f"Perfil: {profile_label} | Voronoi: {'ON' if use_voronoi else 'OFF'}",
            flush=True,
        )
    else:
        agent = QLearningAgent(
            alpha=alpha,
            gamma=gamma,
            epsilon=1.0,
            training=True,
            use_voronoi=use_voronoi,
        )
        print(
            f"Iniciando treino do zero -> {save_path} | Episódios: {episodes} | "
            f"Perfil: {profile_label} | Voronoi: {'ON' if use_voronoi else 'OFF'}",
            flush=True,
        )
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

        # Reaproveita timeline, voronoi, estado e ações seguras entre macro-passos consecutivos
        timeline = build_world_timeline(gs)
        voronoi = compute_voronoi(gs) if use_voronoi else None
        plant_ok = can_plant_safely(gs, me, timeline=timeline)
        state_key = encode_state(
            gs,
            1,
            timeline=timeline,
            can_bomb=plant_ok,
            voronoi=voronoi,
            include_voronoi=use_voronoi,
        )
        allowed = get_safe_actions(gs, 1, timeline=timeline, can_bomb=plant_ok)

        while not gs.game_over and me.alive and gs.current_tick < max_ticks:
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
            prev_my_area = voronoi.areas.get(1, 0) if voronoi is not None else 0
            prev_min_enemy = min_enemy_area(voronoi, 1) if voronoi is not None else 0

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
            timed_out = (
                not gs.game_over
                and me.alive
                and gs.current_tick >= max_ticks
            )
            done = gs.game_over or not me.alive or timed_out
            next_timeline = build_world_timeline(gs)
            next_voronoi = compute_voronoi(gs) if use_voronoi else None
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
                timed_out=timed_out,
                prev_my_area=prev_my_area,
                prev_min_enemy_area=prev_min_enemy,
                voronoi=next_voronoi,
                use_voronoi=use_voronoi,
                reward_profile=reward_weights,
            )

            if done:
                next_state_key = state_key
                next_allowed: list[Action] | None = None
                next_plant_ok = False
            else:
                next_plant_ok = can_plant_safely(gs, me, timeline=next_timeline)
                next_state_key = encode_state(
                    gs,
                    1,
                    timeline=next_timeline,
                    can_bomb=next_plant_ok,
                    voronoi=next_voronoi,
                    include_voronoi=use_voronoi,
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
            voronoi = next_voronoi
            state_key = next_state_key
            allowed = next_allowed if next_allowed is not None else []
            plant_ok = next_plant_ok

        if gs.game_over and gs.winner_id == 1:
            wins += 1
        total_reward_window += ep_reward

        # Decai exploração mais devagar para explorar bem os estados de combate
        agent.epsilon = max(0.08, agent.epsilon * 0.9993)

        if ep % 100 == 0:
            avg_r = total_reward_window / 100
            print(
                f"Ep {ep:4d}/{episodes} | Vitórias (100 ep): {wins:2d} | "
                f"Reward médio: {avg_r:6.2f} | Epsilon: {agent.epsilon:.3f} | "
                f"Estados: {len(agent.q_table)}",
                flush=True,
            )
            wins = 0
            total_reward_window = 0.0

    agent.save(save_path)
    print(f"Modelo salvo em {save_path}!", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina o agente Q-Learning para DynamiteMan (com ou sem Voronoi)."
    )
    parser.add_argument(
        "-e", "--episodes", type=int, default=EPISODES, help="Número de episódios de treino"
    )
    parser.add_argument(
        "-p",
        "--profile",
        type=str,
        choices=list(REWARD_PROFILES.keys()),
        default=None,
        help="Perfil de recompensa do Q-Learning (padrão: definido em TRAINING_CONFIG)",
    )
    parser.add_argument(
        "-q",
        "--qtable",
        type=str,
        default=None,
        help="Caminho do .pkl para salvar (padrão: agents/qtable.pkl ou agents/qtable_<perfil>.pkl)",
    )
    parser.add_argument(
        "--load", type=str, default=None, help="Carrega uma Q-Table existente para continuar o treino"
    )
    parser.add_argument(
        "--voronoi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa (--voronoi) ou desativa (--no-voronoi) o algoritmo de Voronoi no treino",
    )
    parser.add_argument("--alpha", type=float, default=0.15, help="Taxa de aprendizado (alpha)")
    parser.add_argument("--gamma", type=float, default=0.92, help="Fator de desconto (gamma)")
    parser.add_argument(
        "--max-ticks", type=int, default=MAX_TICKS_PER_EPISODE, help="Limite de ticks por episódio"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    profile = args.profile or TRAINING_CONFIG.get("reward_profile", DEFAULT_REWARD_PROFILE)
    if args.qtable is not None:
        save_path = args.qtable
    elif profile == DEFAULT_REWARD_PROFILE:
        save_path = MODEL_PATH
    else:
        save_path = f"agents/qtable_{profile}.pkl"

    train(
        episodes=args.episodes,
        save_path=save_path,
        use_voronoi=args.voronoi,
        alpha=args.alpha,
        gamma=args.gamma,
        max_ticks=args.max_ticks,
        load_path=args.load,
        reward_profile=profile,
    )
