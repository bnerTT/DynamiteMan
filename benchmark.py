"""Suite reproduzível de métricas de desempenho, ablação e validação do DynamiteMan.

Executa experimentos headless com seeds pareadas e reporta:
  1. Inspeção das Q-Tables treinadas (estados, tamanho, política aprendida por contexto)
  2. Experimento 1 — Baseline (vs. 3 RandomWalkBot) + Ablação de Voronoi (ON vs OFF)
  3. Experimento 2 — Arena 4-Way entre os perfis Q-Learning (rotação justa de cantos)
  4. Experimento 3 — Confronto Híbrido: Q-Learning vs. Determinístico (FSM + A*)
  5. Perfil de latência (ms/tick, ms/decisão, P95 e margem para 60 FPS = 16,67 ms)

Uso:
    python benchmark.py
    python benchmark.py --n-baseline 50 --n-q4way 40 --n-mixed 20
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import os
import pickle
import random
import statistics
import time
from typing import Callable

from agents.deterministic import DeterministicAgent
from agents.qlearning.qlearning import ACTIONS, QLearningAgent
from agents.qlearning.rl_utils import count_boxes
from agents.qlearning.voronoi import compute_voronoi
from agents.utils import build_world_timeline, is_centered
from core.commands.gamerules import BASE_SPEED, apply_tick
from core.commands.mapgen import generate_random_map
from core.entities.player import Player
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate, SuddenDeathConfig
from core.vos.position import Position
from main import DETERMINISTIC_CONFIG, GAME_CONFIG
from train import RandomWalkBot

QTABLE_FILES: list[tuple[str, str]] = [
    ("padrao", "agents/qtable.pkl"),
    ("assassino", "agents/qtable_assassino.pkl"),
    ("minerador", "agents/qtable_minerador.pkl"),
    ("pacifista", "agents/qtable_pacifista.pkl"),
    ("estrategista", "agents/qtable_estrategista.pkl"),
    ("pirotecnico", "agents/qtable_pirotecnico.pkl"),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def make_seeded_gamestate(
    controllers: list[Controller],
    seed: int,
    sudden_death: SuddenDeathConfig | None = None,
) -> Gamestate:
    """Cria um Gamestate determinístico a partir de uma seed fixa para comparação justa."""
    width = GAME_CONFIG["width"]
    height = GAME_CONFIG["height"]
    grid_walls = generate_random_map(
        width=width,
        height=height,
        box_density=GAME_CONFIG["box_density"],
        seed=seed,
    )
    flames_grid = [[-1 for _ in range(width)] for _ in range(height)]
    sd = sudden_death if sudden_death is not None else SuddenDeathConfig(**GAME_CONFIG["sudden_death"])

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
        players.append(p)

    return Gamestate(
        width=width,
        height=height,
        grid_walls=grid_walls,
        flames_grid=flames_grid,
        players=players,
        powerup_drop_rate=GAME_CONFIG["powerup_drop_rate"],
        sudden_death=sd,
    )


def inspect_qtables() -> list[dict]:
    """Analisa cobertura de estados, tamanho em disco e política aprendida em cada .pkl."""
    results: list[dict] = []
    for name, path in QTABLE_FILES:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            qt: dict[tuple, list[float]] = pickle.load(f)
        kb = os.path.getsize(path) / 1024.0
        key_len = len(next(iter(qt))) if qt else 0

        argmax_counts: Counter[str] = Counter()
        bomb_on_enemy = [0, 0]  # [escolheu BOMB, total estados elegíveis]
        bomb_on_box = [0, 0]
        escape_follow = [0, 0]

        for state_key, vals in qt.items():
            best_idx = max(range(len(vals)), key=lambda i: vals[i])
            best_act = ACTIONS[best_idx]
            argmax_counts[best_act.name] += 1

            in_danger = state_key[1]
            escape_dir = state_key[2]
            enemy_in_blast = state_key[4]
            near_box = state_key[5]
            plant_ok = state_key[6]

            if not in_danger and plant_ok and enemy_in_blast:
                bomb_on_enemy[1] += 1
                if best_act == Action.BOMB:
                    bomb_on_enemy[0] += 1
            if not in_danger and plant_ok and near_box and not enemy_in_blast:
                bomb_on_box[1] += 1
                if best_act == Action.BOMB:
                    bomb_on_box[0] += 1
            if in_danger and 0 <= escape_dir <= 3:
                escape_follow[1] += 1
                if best_idx == escape_dir:
                    escape_follow[0] += 1

        total = max(1, len(qt))
        results.append(
            {
                "profile": name,
                "path": path,
                "states": len(qt),
                "key_len": key_len,
                "size_kb": round(kb, 1),
                "pct_bomb_all": round(100.0 * argmax_counts["BOMB"] / total, 1),
                "pct_idle_all": round(100.0 * argmax_counts["IDLE"] / total, 1),
                "pct_bomb_enemy": round(
                    100.0 * bomb_on_enemy[0] / max(1, bomb_on_enemy[1]), 1
                ),
                "pct_bomb_box": round(
                    100.0 * bomb_on_box[0] / max(1, bomb_on_box[1]), 1
                ),
                "pct_escape_match": round(
                    100.0 * escape_follow[0] / max(1, escape_follow[1]), 1
                ),
            }
        )
    return results


@dataclass
class AgentStats:
    name: str
    matches: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    total_survival_ticks: int = 0
    total_match_ticks: int = 0
    total_bombs_planted: int = 0
    total_boxes_broken: int = 0
    total_powerups_collected: int = 0
    total_voronoi_triggers: int = 0
    tick_latencies_ms: list[float] = field(default_factory=list)
    decision_latencies_ms: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        m = max(1, self.matches)
        return {
            "name": self.name,
            "matches": self.matches,
            "win_rate_pct": round(100.0 * self.wins / m, 1),
            "loss_rate_pct": round(100.0 * self.losses / m, 1),
            "draw_rate_pct": round(100.0 * self.draws / m, 1),
            "avg_survival_s": round((self.total_survival_ticks / m) / 60.0, 1),
            "avg_match_s": round((self.total_match_ticks / m) / 60.0, 1),
            "avg_bombs": round(self.total_bombs_planted / m, 1),
            "avg_boxes_broken": round(self.total_boxes_broken / m, 1),
            "avg_powerups": round(self.total_powerups_collected / m, 1),
            "avg_voronoi_triggers": round(self.total_voronoi_triggers / m, 1),
            "avg_tick_ms": round(statistics.mean(self.tick_latencies_ms), 4)
            if self.tick_latencies_ms
            else 0.0,
            "avg_decision_ms": round(statistics.mean(self.decision_latencies_ms), 3)
            if self.decision_latencies_ms
            else 0.0,
            "p95_decision_ms": round(percentile(self.decision_latencies_ms, 95), 3),
        }


def run_match_and_record(
    named_factories: list[tuple[str, Callable[[], Controller]]],
    seed: int,
    stats_by_name: dict[str, AgentStats],
    record_names: set[str] | None = None,
    sudden_death: SuddenDeathConfig | None = None,
) -> None:
    """Executa 1 partida completa, coletando métricas por agente sem alterar o motor."""
    random.seed(seed)
    controllers = [factory() for _, factory in named_factories]
    names_by_pid = {pid: name for pid, (name, _) in enumerate(named_factories, start=1)}
    gs = make_seeded_gamestate(controllers, seed=seed, sudden_death=sudden_death)

    initial_boxes = count_boxes(gs)
    alive_ticks = {pid: 0 for pid in names_by_pid}
    bombs_planted = {pid: 0 for pid in names_by_pid}
    voronoi_triggers = {pid: 0 for pid in names_by_pid}
    seen_bomb_ids: set[int] = set()
    prev_voronoi_active = {pid: False for pid in names_by_pid}
    max_ticks = gs.sudden_death.max_ticks if gs.sudden_death.max_ticks > 0 else 60 * 120

    while not gs.game_over and gs.current_tick < max_ticks:
        actions_map: dict[int, list[Action]] = {}
        for p in gs.players:
            if not p.alive:
                continue
            alive_ticks[p.id] = gs.current_tick + 1
            name = names_by_pid[p.id]
            should_time = record_names is None or name in record_names
            centered = is_centered(p)

            t0 = time.perf_counter()
            acts = p.controller.get_actions(gs, p.id)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            actions_map[p.id] = acts

            if should_time:
                st = stats_by_name[name]
                st.tick_latencies_ms.append(dt_ms)
                if centered:
                    st.decision_latencies_ms.append(dt_ms)

            if isinstance(p.controller, QLearningAgent):
                is_active = p.controller.voronoi_active
                if is_active and not prev_voronoi_active[p.id]:
                    voronoi_triggers[p.id] += 1
                prev_voronoi_active[p.id] = is_active

        apply_tick(gs, actions_map)

        for b in gs.bombs:
            if b.id not in seen_bomb_ids:
                seen_bomb_ids.add(b.id)
                if b.owner_id in bombs_planted:
                    bombs_planted[b.owner_id] += 1

    boxes_broken = initial_boxes - count_boxes(gs)

    for p in gs.players:
        name = names_by_pid[p.id]
        if record_names is not None and name not in record_names:
            continue
        st = stats_by_name[name]
        st.matches += 1
        if gs.game_over and gs.winner_id == p.id:
            st.wins += 1
        elif not gs.game_over or gs.winner_id is None:
            st.draws += 1
        else:
            st.losses += 1

        st.total_survival_ticks += alive_ticks[p.id]
        st.total_match_ticks += gs.current_tick
        st.total_bombs_planted += bombs_planted[p.id]
        st.total_boxes_broken += boxes_broken
        powerups_gained = (
            (p.bomb_capacity - 1) + (p.blast_radius - 2) + p.speed_powerups
        )
        st.total_powerups_collected += max(0, powerups_gained)
        st.total_voronoi_triggers += voronoi_triggers[p.id]


def benchmark_primitives(n_samples: int = 300) -> dict:
    """Mede o custo isolado de build_world_timeline() e compute_voronoi()."""
    gs = make_seeded_gamestate(
        [RandomWalkBot() for _ in range(4)],
        seed=2026,
    )
    tl_ms: list[float] = []
    vor_ms: list[float] = []

    for _ in range(n_samples):
        t0 = time.perf_counter()
        build_world_timeline(gs)
        tl_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        compute_voronoi(gs)
        vor_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "samples": n_samples,
        "world_timeline_avg_ms": round(statistics.mean(tl_ms), 4),
        "world_timeline_p95_ms": round(percentile(tl_ms, 95), 4),
        "voronoi_avg_ms": round(statistics.mean(vor_ms), 4),
        "voronoi_p95_ms": round(percentile(vor_ms, 95), 4),
    }


def run_baseline_suite(n_qlearning: int, n_det: int) -> list[dict]:
    """Experimento 1: cada agente (P1) contra 3 RandomWalkBot em mapas pareados."""
    candidates: list[tuple[str, Callable[[], Controller], int]] = []

    if os.path.exists("agents/qtable.pkl"):
        candidates.append(
            (
                "Q-Learning Padrão (Voronoi ON)",
                lambda: QLearningAgent.load("agents/qtable.pkl", training=False, use_voronoi=True),
                n_qlearning,
            )
        )
        candidates.append(
            (
                "Q-Learning Padrão (Voronoi OFF)",
                lambda: QLearningAgent.load("agents/qtable.pkl", training=False, use_voronoi=False),
                n_qlearning,
            )
        )
    for label, path in [
        ("Q-Learning Assassino (Voronoi ON)", "agents/qtable_assassino.pkl"),
        ("Q-Learning Minerador (Voronoi ON)", "agents/qtable_minerador.pkl"),
        ("Q-Learning Pacifista (Voronoi ON)", "agents/qtable_pacifista.pkl"),
    ]:
        if os.path.exists(path):
            candidates.append(
                (
                    label,
                    lambda p=path: QLearningAgent.load(p, training=False, use_voronoi=True),
                    n_qlearning,
                )
            )
    candidates.append(
        (
            "Determinístico FSM (Equilibrado)",
            lambda: DeterministicAgent(config=DETERMINISTIC_CONFIG),
            n_det,
        )
    )

    summaries: list[dict] = []
    for name, factory, n_matches in candidates:
        stats = {name: AgentStats(name=name)}
        for i in range(n_matches):
            named = [
                (name, factory),
                ("RW2", RandomWalkBot),
                ("RW3", RandomWalkBot),
                ("RW4", RandomWalkBot),
            ]
            run_match_and_record(
                named,
                seed=1000 + i,
                stats_by_name=stats,
                record_names={name},
            )
        summaries.append(stats[name].summary())
    return summaries


def run_4way_tournament(
    roster: list[tuple[str, Callable[[], Controller]]],
    n_matches: int,
    base_seed: int,
) -> list[dict]:
    """Arena 4-Way com rotação cíclica de cantos para eliminar viés posicional."""
    stats = {name: AgentStats(name=name) for name, _ in roster}
    for i in range(n_matches):
        shift = i % len(roster)
        rotated = roster[shift:] + roster[:shift]
        run_match_and_record(
            rotated,
            seed=base_seed + i,
            stats_by_name=stats,
        )
    return [stats[name].summary() for name, _ in roster]


def print_table(title: str, rows: list[dict], columns: list[tuple[str, str]]) -> None:
    print(f"\n=== {title} ===", flush=True)
    if not rows:
        print("(sem dados)", flush=True)
        return
    headers = [hdr for hdr, _ in columns]
    widths = [
        max(len(hdr), *(len(str(r.get(key, ""))) for r in rows))
        for hdr, key in columns
    ]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for r in rows:
        print(fmt.format(*(str(r.get(key, "")) for _, key in columns)), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa benchmarks reproduzíveis de desempenho, ablação e latência do DynamiteMan."
    )
    parser.add_argument(
        "--n-baseline",
        type=int,
        default=20,
        help="Número de partidas por agente Q-Learning no Experimento 1 (padrão: 20)",
    )
    parser.add_argument(
        "--n-det-baseline",
        type=int,
        default=20,
        help="Número de partidas do Determinístico no Experimento 1 (padrão: 20)",
    )
    parser.add_argument(
        "--n-q4way",
        type=int,
        default=24,
        help="Número de partidas da Arena 4-Way entre perfis Q-Learning (padrão: 24)",
    )
    parser.add_argument(
        "--n-mixed",
        type=int,
        default=12,
        help="Número de partidas do Confronto Híbrido Q-Learning vs Determinístico (padrão: 12)",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Opcional: salva relatório completo em JSON no caminho informado",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    # 1. Inspeção das Q-Tables
    qt_rows = inspect_qtables()
    print_table(
        "1. INSPEÇÃO DAS Q-TABLES TREINADAS",
        qt_rows,
        [
            ("Perfil", "profile"),
            ("Estados", "states"),
            ("Chave", "key_len"),
            ("Tamanho KB", "size_kb"),
            ("% BOMB geral", "pct_bomb_all"),
            ("% BOMB c/ inimigo", "pct_bomb_enemy"),
            ("% BOMB c/ caixa", "pct_bomb_box"),
            ("% Fuga=escape_dir", "pct_escape_match"),
        ],
    )

    # 2. Experimento 1: Baseline + Ablação de Voronoi
    baseline_rows = run_baseline_suite(
        n_qlearning=args.n_baseline,
        n_det=args.n_det_baseline,
    )
    print_table(
        "2. EXPERIMENTO 1 — BASELINE (vs. 3 RandomWalkBot) E ABLAÇÃO DE VORONOI",
        baseline_rows,
        [
            ("Agente", "name"),
            ("N", "matches"),
            ("Vitória %", "win_rate_pct"),
            ("Empate %", "draw_rate_pct"),
            ("Duração (s)", "avg_match_s"),
            ("Bombas/j", "avg_bombs"),
            ("Caixas/j", "avg_boxes_broken"),
            ("PowerUp/j", "avg_powerups"),
            ("Voronoi/j", "avg_voronoi_triggers"),
            ("Tick ms", "avg_tick_ms"),
            ("Decisão ms", "avg_decision_ms"),
            ("P95 dec ms", "p95_decision_ms"),
        ],
    )

    # 3. Experimento 2: Arena 4-Way entre personalidades Q-Learning
    q4_roster: list[tuple[str, Callable[[], Controller]]] = []
    for label, path in [
        ("QL Padrão", "agents/qtable.pkl"),
        ("QL Assassino", "agents/qtable_assassino.pkl"),
        ("QL Minerador", "agents/qtable_minerador.pkl"),
        ("QL Pacifista", "agents/qtable_pacifista.pkl"),
    ]:
        if os.path.exists(path):
            q4_roster.append(
                (label, lambda p=path: QLearningAgent.load(p, training=False, use_voronoi=True))
            )

    q4_rows = (
        run_4way_tournament(q4_roster, n_matches=args.n_q4way, base_seed=3000)
        if len(q4_roster) == 4
        else []
    )
    print_table(
        f"3. EXPERIMENTO 2 — ARENA 4-WAY ENTRE PERFIS Q-LEARNING (N={args.n_q4way}, cantos rotacionados)",
        q4_rows,
        [
            ("Agente", "name"),
            ("Vitória %", "win_rate_pct"),
            ("Empate %", "draw_rate_pct"),
            ("Sobreviv. (s)", "avg_survival_s"),
            ("Bombas/j", "avg_bombs"),
            ("PowerUp/j", "avg_powerups"),
            ("Voronoi/j", "avg_voronoi_triggers"),
            ("Decisão ms", "avg_decision_ms"),
        ],
    )

    # 4. Experimento 3: Confronto Híbrido (3 Q-Learning vs. Determinístico FSM)
    mixed_roster: list[tuple[str, Callable[[], Controller]]] = [
        ("Determinístico FSM", lambda: DeterministicAgent(config=DETERMINISTIC_CONFIG)),
    ]
    for label, path in [
        ("QL Padrão", "agents/qtable.pkl"),
        ("QL Assassino", "agents/qtable_assassino.pkl"),
        ("QL Pacifista", "agents/qtable_pacifista.pkl"),
    ]:
        if os.path.exists(path):
            mixed_roster.append(
                (label, lambda p=path: QLearningAgent.load(p, training=False, use_voronoi=True))
            )

    mixed_rows = (
        run_4way_tournament(mixed_roster, n_matches=args.n_mixed, base_seed=5000)
        if len(mixed_roster) == 4
        else []
    )
    print_table(
        f"4. EXPERIMENTO 3 — CONFRONTO HÍBRIDO: Q-LEARNING vs DETERMINÍSTICO FSM (N={args.n_mixed}, cantos rotacionados)",
        mixed_rows,
        [
            ("Agente", "name"),
            ("Vitória %", "win_rate_pct"),
            ("Empate %", "draw_rate_pct"),
            ("Sobreviv. (s)", "avg_survival_s"),
            ("Bombas/j", "avg_bombs"),
            ("PowerUp/j", "avg_powerups"),
            ("Tick ms", "avg_tick_ms"),
            ("Decisão ms", "avg_decision_ms"),
            ("P95 dec ms", "p95_decision_ms"),
        ],
    )

    # 5. Micro-benchmark de primitivas
    prim = benchmark_primitives(n_samples=300)
    print("\n=== 5. MICRO-BENCHMARK DE PRIMITIVAS (300 amostras) ===")
    print(
        f"build_world_timeline(): média {prim['world_timeline_avg_ms']} ms | P95 {prim['world_timeline_p95_ms']} ms"
    )
    print(
        f"compute_voronoi():      média {prim['voronoi_avg_ms']} ms | P95 {prim['voronoi_p95_ms']} ms"
    )
    print(f"Orçamento 60 FPS:       16.67 ms/frame")
    print(f"\nTempo total do benchmark: {time.perf_counter() - t_start:.1f}s")

    if args.json_out:
        report = {
            "qtables": qt_rows,
            "baseline_and_ablation": baseline_rows,
            "qlearning_4way": q4_rows,
            "mixed_vs_deterministic": mixed_rows,
            "primitives": prim,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Relatório JSON salvo em: {args.json_out}")


if __name__ == "__main__":
    main()
