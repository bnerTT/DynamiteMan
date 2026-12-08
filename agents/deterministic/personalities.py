"""Personalidades do agente determinístico, independentes da interface gráfica."""
from copy import deepcopy
from enum import StrEnum


class BotPersonality(StrEnum):
    BALANCED = "Equilibrado"
    COWARD = "Ultra Covarde"
    BOX_BREAKER = "Destruidor de Caixas"
    EUPHORIC = "Eufórico"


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

_PERSONALITY_OVERRIDES = {
    BotPersonality.BALANCED: {},
    BotPersonality.COWARD: {
        "fsm": {"coward_enemy_distance": 4, "min_safe_moves": 2, "enable_attack": False, "enable_collect": True},
        "survive": {
            "max_distance": 5,
            "enemy_distance": 6.0,
            "dead_end_penalty": 15.0,
            "enemy_line_penalty": 6.0,
        },
        "path": {"enemy_adjacent": 40.0, "enemy_near": 20.0},
    },
    BotPersonality.BOX_BREAKER: {
        "fsm": {"coward_enemy_distance": 1, "min_safe_moves": 1, "enable_attack": False, "enable_collect": True},
        "break_boxes": {
            "max_distance": None,
            "box_hit": 20.0,
            "travel_cost": 1.0,
            "enemy_too_close_penalty": 2.0,
        },
        "survive": {"max_distance": 3, "enemy_distance": 2.0},
    },
    BotPersonality.EUPHORIC: EUPHORIC_CONFIG,
}


def personality_config(personality: BotPersonality) -> dict:
    """Retorna um perfil completo e independente, sem herdar pesos do anterior."""
    config = deepcopy(DETERMINISTIC_CONFIG)
    for section, overrides in _PERSONALITY_OVERRIDES[BotPersonality(personality)].items():
        config[section].update(overrides)
    return config
