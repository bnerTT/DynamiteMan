"""Torneio completo 1v1 (Round-Robin) entre todos os perfis de Q-Learning e da FSM Determinística.

Executa em paralelo com seeds determinísticas e lados alternados:
  0. Inspeção das 6 Q-Tables treinadas
  1. Torneio 1 — Q-Learning × Q-Learning (6 perfis, 15 pares, matriz 6×6)
  2. Torneio 2 — FSM × FSM (3 perfis, 3 pares, matriz 3×3 + distribuição de modos)
  3. Torneio 3 — Q-Learning × FSM (6 × 3 = 18 confrontos, matriz 6×3 + placar agregado)

Uso:
    python tournament.py
    python tournament.py --n-ql 10 --n-fsm 6 --n-cross 6
"""

from __future__ import annotations

import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import itertools
import json
import random
import time

import pygame

from agents.deterministic import DeterministicAgent
from agents.qlearning.qlearning import QLearningAgent
from agents.qlearning.rl_utils import count_boxes
from benchmark import inspect_qtables, print_table
from core.commands.gamerules import BASE_SPEED, apply_tick
from core.commands.mapgen import generate_random_map
from core.entities.player import Player
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.direction import Direction
from core.vos.gamestate import Gamestate, SuddenDeathConfig
from core.vos.position import Position
from main import DETERMINISTIC_CONFIG, DETERMINISTIC_PRESETS, GAME_CONFIG

QL_SPECS: dict[str, str] = {
    "QL:padrao": "agents/qtable.pkl",
    "QL:assassino": "agents/qtable_assassino.pkl",
    "QL:estrategista": "agents/qtable_estrategista.pkl",
    "QL:minerador": "agents/qtable_minerador.pkl",
    "QL:pacifista": "agents/qtable_pacifista.pkl",
    "QL:pirotecnico": "agents/qtable_pirotecnico.pkl",
}

FSM_SPECS: dict[str, int | None] = {
    "FSM:equilibrado": None,
    "FSM:covarde": pygame.K_2,
    "FSM:destruidor": pygame.K_3,
}


def build_agent(spec_name: str) -> Controller:
    if spec_name in QL_SPECS:
        return QLearningAgent.load(
            QL_SPECS[spec_name], training=False, use_voronoi=True
        )
    if spec_name in FSM_SPECS:
        ag = DeterministicAgent(config=DETERMINISTIC_CONFIG)
        preset_key = FSM_SPECS[spec_name]
        if preset_key is not None:
            ag.update_config(DETERMINISTIC_PRESETS[preset_key][1])
        return ag
    raise ValueError(f"Agente desconhecido: {spec_name}")


def make_1v1_gamestate(c1: Controller, c2: Controller, seed: int) -> Gamestate:
    width = GAME_CONFIG["width"]
    height = GAME_CONFIG["height"]
    grid_walls = generate_random_map(
        width=width,
        height=height,
        box_density=GAME_CONFIG["box_density"],
        seed=seed,
    )
    flames_grid = [[-1 for _ in range(width)] for _ in range(height)]
    sd = SuddenDeathConfig(**GAME_CONFIG["sudden_death"])

    starts = [
        (1, Position(0, 0), Direction.RIGHT, c1),
        (2, Position(width - 1, height - 1), Direction.LEFT, c2),
    ]
    players: list[Player] = []
    for pid, pos, facing, ctrl in starts:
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


def _run_single_1v1(job: tuple[str, str, int, bool]) -> dict:
    """Worker de processo único para executar 1 partida 1v1 com seed fixa."""
    name_a, name_b, seed, swapped = job
    p1_name, p2_name = (name_b, name_a) if swapped else (name_a, name_b)

    random.seed(seed)
    c1 = build_agent(p1_name)
    c2 = build_agent(p2_name)
    gs = make_1v1_gamestate(c1, c2, seed=seed)

    initial_boxes = count_boxes(gs)
    alive_ticks = {1: 0, 2: 0}
    bombs_planted = {1: 0, 2: 0}
    seen_bombs: set[int] = set()
    mode_ticks: dict[int, Counter[str]] = {1: Counter(), 2: Counter()}
    max_ticks = gs.sudden_death.max_ticks if gs.sudden_death.max_ticks > 0 else 60 * 120

    while not gs.game_over and gs.current_tick < max_ticks:
        actions_map: dict[int, list[Action]] = {}
        for p in gs.players:
            if not p.alive:
                continue
            alive_ticks[p.id] = gs.current_tick + 1
            actions_map[p.id] = p.controller.get_actions(gs, p.id)
            if isinstance(p.controller, DeterministicAgent):
                mode_ticks[p.id][p.controller.mode.name] += 1

        apply_tick(gs, actions_map)

        for b in gs.bombs:
            if b.id not in seen_bombs:
                seen_bombs.add(b.id)
                if b.owner_id in bombs_planted:
                    bombs_planted[b.owner_id] += 1

    boxes_broken = initial_boxes - count_boxes(gs)
    winner_name: str | None = None
    if gs.game_over and gs.winner_id == 1:
        winner_name = p1_name
    elif gs.game_over and gs.winner_id == 2:
        winner_name = p2_name

    per_player: dict[str, dict] = {}
    for p, pname in zip(gs.players, (p1_name, p2_name)):
        pu = max(0, (p.bomb_capacity - 1) + (p.blast_radius - 2) + p.speed_powerups)
        per_player[pname] = {
            "alive_ticks": alive_ticks[p.id],
            "bombs": bombs_planted[p.id],
            "powerups": pu,
            "modes": dict(mode_ticks[p.id]),
        }

    return {
        "a": name_a,
        "b": name_b,
        "winner": winner_name,
        "ticks": gs.current_tick,
        "boxes_broken": boxes_broken,
        "players": per_player,
    }


@dataclass
class FighterStats:
    name: str
    matches: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    survival_ticks: int = 0
    bombs: int = 0
    boxes_broken: int = 0
    powerups: int = 0
    mode_ticks: Counter[str] = field(default_factory=Counter)

    @property
    def points(self) -> int:
        return self.wins * 3 + self.draws

    def to_row(self, include_modes: bool = False) -> dict:
        m = max(1, self.matches)
        row = {
            "agent": self.name,
            "matches": self.matches,
            "record": f"{self.wins}-{self.draws}-{self.losses}",
            "win_pct": round(100.0 * self.wins / m, 1),
            "draw_pct": round(100.0 * self.draws / m, 1),
            "loss_pct": round(100.0 * self.losses / m, 1),
            "pts": self.points,
            "surv_s": round((self.survival_ticks / m) / 60.0, 1),
            "bombs": round(self.bombs / m, 1),
            "boxes": round(self.boxes_broken / m, 1),
            "powerups": round(self.powerups / m, 1),
        }
        if include_modes:
            tot_m = max(1, sum(self.mode_ticks.values()))
            row["pct_survive"] = round(100.0 * self.mode_ticks["SURVIVE"] / tot_m, 1)
            row["pct_break"] = round(100.0 * self.mode_ticks["BREAK_BOXES"] / tot_m, 1)
            row["pct_collect"] = round(100.0 * self.mode_ticks["COLLECT"] / tot_m, 1)
        return row


def run_jobs(
    jobs: list[tuple[str, str, int, bool]], workers: int
) -> list[dict]:
    if workers <= 1:
        return [_run_single_1v1(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_single_1v1, jobs))


def aggregate_round_robin(
    names: list[str], results: list[dict], include_modes: bool = False
) -> tuple[list[dict], list[dict]]:
    stats = {n: FighterStats(name=n) for n in names}
    h2h: dict[tuple[str, str], list[int]] = {
        (a, b): [0, 0, 0] for a in names for b in names if a != b
    }

    for r in results:
        a, b, w = r["a"], r["b"], r["winner"]
        for name in (a, b):
            st = stats[name]
            st.matches += 1
            if w == name:
                st.wins += 1
            elif w is None:
                st.draws += 1
            else:
                st.losses += 1
            pdata = r["players"][name]
            st.survival_ticks += pdata["alive_ticks"]
            st.bombs += pdata["bombs"]
            st.boxes_broken += r["boxes_broken"]
            st.powerups += pdata["powerups"]
            st.mode_ticks.update(pdata["modes"])

        if w == a:
            h2h[(a, b)][0] += 1
            h2h[(b, a)][2] += 1
        elif w == b:
            h2h[(a, b)][2] += 1
            h2h[(b, a)][0] += 1
        else:
            h2h[(a, b)][1] += 1
            h2h[(b, a)][1] += 1

    ranking = sorted(
        stats.values(),
        key=lambda s: (s.points, s.wins, -s.losses, s.survival_ticks),
        reverse=True,
    )
    ranking_rows = [s.to_row(include_modes=include_modes) for s in ranking]

    matrix_rows: list[dict] = []
    for a in names:
        row: dict[str, str] = {"Agente": a}
        for b in names:
            if a == b:
                row[b] = "  ---  "
            else:
                w_, d_, l_ = h2h[(a, b)]
                row[b] = f"{w_}-{d_}-{l_}"
        matrix_rows.append(row)

    return ranking_rows, matrix_rows


def aggregate_cross(
    ql_names: list[str], fsm_names: list[str], results: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    ql_stats = {n: FighterStats(name=n) for n in ql_names}
    fsm_stats = {n: FighterStats(name=n) for n in fsm_names}
    cell: dict[tuple[str, str], list[int]] = {
        (q, f): [0, 0, 0] for q in ql_names for f in fsm_names
    }
    ql_total_wins = 0
    fsm_total_wins = 0
    total_draws = 0

    for r in results:
        q, f, w = r["a"], r["b"], r["winner"]
        if w == q:
            cell[(q, f)][0] += 1
            ql_total_wins += 1
        elif w == f:
            cell[(q, f)][2] += 1
            fsm_total_wins += 1
        else:
            cell[(q, f)][1] += 1
            total_draws += 1

        for name, bucket in ((q, ql_stats), (f, fsm_stats)):
            st = bucket[name]
            st.matches += 1
            if w == name:
                st.wins += 1
            elif w is None:
                st.draws += 1
            else:
                st.losses += 1
            pdata = r["players"][name]
            st.survival_ticks += pdata["alive_ticks"]
            st.bombs += pdata["bombs"]
            st.boxes_broken += r["boxes_broken"]
            st.powerups += pdata["powerups"]
            st.mode_ticks.update(pdata["modes"])

    matrix_rows: list[dict] = []
    for q in ql_names:
        row: dict[str, str] = {"Q-Learning": q}
        for f in fsm_names:
            w_, d_, l_ = cell[(q, f)]
            row[f] = f"{w_}V-{d_}E-{l_}D"
        st = ql_stats[q]
        row["Total (V-E-D)"] = f"{st.wins}-{st.draws}-{st.losses}"
        row["Vit %"] = f"{round(100.0 * st.wins / max(1, st.matches), 1)}%"
        row["Bombas/j"] = f"{round(st.bombs / max(1, st.matches), 1)}"
        matrix_rows.append(row)

    fsm_rows = [
        fsm_stats[f].to_row(include_modes=True)
        for f in fsm_names
    ]
    n_tot = max(1, len(results))
    overall = {
        "total_matches": len(results),
        "ql_wins": ql_total_wins,
        "ql_win_pct": round(100.0 * ql_total_wins / n_tot, 1),
        "draws": total_draws,
        "draw_pct": round(100.0 * total_draws / n_tot, 1),
        "fsm_wins": fsm_total_wins,
        "fsm_win_pct": round(100.0 * fsm_total_wins / n_tot, 1),
    }
    return matrix_rows, fsm_rows, overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Torneio 1v1 completo entre os perfis Q-Learning e FSM Determinística."
    )
    parser.add_argument("--n-ql", type=int, default=10, help="Partidas por par no QL×QL (padrão: 10)")
    parser.add_argument("--n-fsm", type=int, default=6, help="Partidas por par no FSM×FSM (padrão: 6)")
    parser.add_argument("--n-cross", type=int, default=6, help="Partidas por par no QL×FSM (padrão: 6)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(6, (os.cpu_count() or 2))),
        help="Número de processos paralelos",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Salvar JSON com todos os resultados")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    print(f"Iniciando torneio com {args.workers} workers paralelos...", flush=True)

    # 0. Inspeção das 6 Q-Tables
    qt_rows = inspect_qtables()
    print_table(
        "0. INSPEÇÃO DE TODAS AS 6 Q-TABLES TREINADAS",
        qt_rows,
        [
            ("Perfil", "profile"),
            ("Estados", "states"),
            ("KB", "size_kb"),
            ("% BOMB geral", "pct_bomb_all"),
            ("% BOMB c/ inimigo", "pct_bomb_enemy"),
            ("% BOMB c/ caixa", "pct_bomb_box"),
            ("% Fuga=escape", "pct_escape_match"),
        ],
    )

    # 1. Torneio QL × QL
    ql_names = [n for n, p in QL_SPECS.items() if os.path.exists(p)]
    ql_jobs: list[tuple[str, str, int, bool]] = []
    for pair_idx, (a, b) in enumerate(itertools.combinations(ql_names, 2)):
        for m in range(args.n_ql):
            ql_jobs.append((a, b, 10000 + pair_idx * 100 + m, (m % 2 == 1)))

    t1 = time.perf_counter()
    ql_results = run_jobs(ql_jobs, workers=args.workers)
    ql_ranking, ql_matrix = aggregate_round_robin(ql_names, ql_results)
    print(f"\n[Torneio 1 concluído: {len(ql_results)} partidas em {time.perf_counter()-t1:.1f}s]", flush=True)
    print_table(
        f"1A. RANKING — Q-LEARNING × Q-LEARNING (1v1, {args.n_ql} partidas/par = {len(ql_results)} jogos)",
        ql_ranking,
        [
            ("Agente", "agent"),
            ("J", "matches"),
            ("V-E-D", "record"),
            ("Vit %", "win_pct"),
            ("Emp %", "draw_pct"),
            ("Pts", "pts"),
            ("Sobrev (s)", "surv_s"),
            ("Bombas/j", "bombs"),
            ("PowerUp/j", "powerups"),
        ],
    )
    print_table(
        "1B. MATRIZ 6×6 — Q-LEARNING × Q-LEARNING (V-E-D da linha contra a coluna)",
        ql_matrix,
        [("Agente", "Agente")] + [(n.replace("QL:", ""), n) for n in ql_names],
    )

    # 2. Torneio FSM × FSM
    fsm_names = list(FSM_SPECS.keys())
    fsm_jobs: list[tuple[str, str, int, bool]] = []
    for pair_idx, (a, b) in enumerate(itertools.combinations(fsm_names, 2)):
        for m in range(args.n_fsm):
            fsm_jobs.append((a, b, 20000 + pair_idx * 100 + m, (m % 2 == 1)))

    t2 = time.perf_counter()
    fsm_results = run_jobs(fsm_jobs, workers=args.workers)
    fsm_ranking, fsm_matrix = aggregate_round_robin(fsm_names, fsm_results, include_modes=True)
    print(f"\n[Torneio 2 concluído: {len(fsm_results)} partidas em {time.perf_counter()-t2:.1f}s]", flush=True)
    print_table(
        f"2A. RANKING — FSM × FSM (1v1, {args.n_fsm} partidas/par = {len(fsm_results)} jogos)",
        fsm_ranking,
        [
            ("Agente", "agent"),
            ("J", "matches"),
            ("V-E-D", "record"),
            ("Vit %", "win_pct"),
            ("Emp %", "draw_pct"),
            ("Sobrev (s)", "surv_s"),
            ("Bombas/j", "bombs"),
            ("PowerUp/j", "powerups"),
            ("% SURV", "pct_survive"),
            ("% BREAK", "pct_break"),
            ("% COLL", "pct_collect"),
        ],
    )
    print_table(
        "2B. MATRIZ 3×3 — FSM × FSM (V-E-D da linha contra a coluna)",
        fsm_matrix,
        [("Agente", "Agente")] + [(n.replace("FSM:", ""), n) for n in fsm_names],
    )

    # 3. Torneio Cruzado QL × FSM
    cross_jobs: list[tuple[str, str, int, bool]] = []
    for pair_idx, (q, f) in enumerate(itertools.product(ql_names, fsm_names)):
        for m in range(args.n_cross):
            cross_jobs.append((q, f, 30000 + pair_idx * 100 + m, (m % 2 == 1)))

    t3 = time.perf_counter()
    cross_results = run_jobs(cross_jobs, workers=args.workers)
    cross_matrix, cross_fsm_rows, cross_overall = aggregate_cross(
        ql_names, fsm_names, cross_results
    )
    print(f"\n[Torneio 3 concluído: {len(cross_results)} partidas em {time.perf_counter()-t3:.1f}s]", flush=True)
    print_table(
        f"3A. MATRIZ 6×3 — Q-LEARNING vs. FSM ({args.n_cross} partidas/par = {len(cross_results)} jogos)",
        cross_matrix,
        [("Q-Learning", "Q-Learning")]
        + [(f.replace("FSM:", "vs "), f) for f in fsm_names]
        + [("Total (V-E-D)", "Total (V-E-D)"), ("Vit %", "Vit %"), ("Bombas/j", "Bombas/j")],
    )
    print_table(
        "3B. DESEMPENHO DOS 3 PERFIS FSM CONTRA TODOS OS Q-LEARNING",
        cross_fsm_rows,
        [
            ("Agente", "agent"),
            ("J", "matches"),
            ("V-E-D", "record"),
            ("Vit %", "win_pct"),
            ("Emp %", "draw_pct"),
            ("Sobrev (s)", "surv_s"),
            ("Bombas/j", "bombs"),
            ("PowerUp/j", "powerups"),
            ("% SURV", "pct_survive"),
            ("% BREAK", "pct_break"),
            ("% COLL", "pct_collect"),
        ],
    )
    print(
        f"\n=== PLACAR AGREGADO QL vs. FSM ({cross_overall['total_matches']} partidas) ===",
        flush=True,
    )
    print(
        f"Q-Learning venceu: {cross_overall['ql_wins']} ({cross_overall['ql_win_pct']}%) | "
        f"Empates: {cross_overall['draws']} ({cross_overall['draw_pct']}%) | "
        f"FSM venceu: {cross_overall['fsm_wins']} ({cross_overall['fsm_win_pct']}%)",
        flush=True,
    )
    print(f"\nTempo total dos 3 torneios: {time.perf_counter() - t0:.1f}s", flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "qtables": qt_rows,
                    "ql_vs_ql": {"ranking": ql_ranking, "matrix": ql_matrix},
                    "fsm_vs_fsm": {"ranking": fsm_ranking, "matrix": fsm_matrix},
                    "ql_vs_fsm": {
                        "matrix": cross_matrix,
                        "fsm_summary": cross_fsm_rows,
                        "overall": cross_overall,
                    },
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Resultados salvos em: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
