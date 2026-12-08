from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any

from agents.deterministic.modes import (
    attack_action,
    break_boxes_action,
    collect_action,
    pick_best_box_target,
    pick_best_collect_target,
    pick_best_survive_cell,
    survive_action,
)
from agents.deterministic.scoring import (
    BreakBoxesWeights,
    CollectWeights,
    PathPenaltyWeights,
    SurviveWeights,
    nearest_enemy_distance,
)
from agents.inteligence.ports.portsIn.searchInteligence import SearchInteligence
from agents.inteligence.useCase.SearchInteligenteUseCase import (
    SearchInteligenteUseCase,
)
from agents.inteligence.useCase.EuphorickAttackUseCase import EuphoricAttackUseCase
from agents.deterministic.personalities import BotPersonality, personality_config
from agents.pathfinding import safe_move_actions
from agents.utils import (
    Cell,
    WorldTimeline,
    build_world_timeline,
    get_enemies,
    get_player,
    is_centered,
    is_in_danger,
    player_cell,
)
from core.ports.controller import Controller
from core.vos.action import Action
from core.vos.gamestate import Gamestate


class AgentMode(Enum):
    SURVIVE = auto()
    BREAK_BOXES = auto()
    COLLECT = auto()
    ATTACK = auto()


@dataclass(frozen=True)
class FSMConfig:
    """Parâmetros de transição da máquina de estados do agente determinístico."""

    coward_enemy_distance: int = 2  # Inimigo a <= N passos aciona SURVIVE (modo covarde)
    min_safe_moves: int = 2         # Menos que N saídas seguras aciona SURVIVE
    blast_radius: int = 2           # Raio da bomba considerado no planejamento
    enable_collect: bool = True     # Ativa busca de power-ups via SearchInteligenteUseCase
    enable_attack: bool = False     # Prioriza ataque e desativa recuo por proximidade


class DeterministicAgent(Controller):
    """Agente determinístico baseado em Máquina de Estados (FSM) + A* temporal ponderado.

    Aceita um mapa simples (`dict`) de configuração tanto na criação quanto em runtime
    via `update_config(...)`:

        {
            "fsm": {"coward_enemy_distance": 2, "enable_collect": True, ...},
            "survive": {"max_distance": 4, "enemy_distance": 3.0, ...},
            "break_boxes": {"box_hit": 10.0, "travel_cost": 2.0, ...},
            "collect": {"base_reward": 20.0, "travel_cost": 2.0, ...},
            "path": {"enemy_adjacent": 25.0, "future_danger": 15.0, ...},
        }
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        search_use_case: SearchInteligence | None = None,
        attack_use_case: EuphoricAttackUseCase | None = None,
        *,
        personality: BotPersonality | None = None,
    ) -> None:
        self.fsm: FSMConfig = FSMConfig()
        self.survive_weights: SurviveWeights = SurviveWeights()
        self.break_boxes_weights: BreakBoxesWeights = BreakBoxesWeights()
        self.collect_weights: CollectWeights = CollectWeights()
        self.path_weights: PathPenaltyWeights = PathPenaltyWeights()
        self.search_use_case: SearchInteligence = (
            search_use_case if search_use_case is not None else SearchInteligenteUseCase()
        )

        self.attack_use_case = (
            attack_use_case if attack_use_case is not None else EuphoricAttackUseCase()
        )
        self._attack_path: list[Cell] | None = None

        self.mode: AgentMode = AgentMode.BREAK_BOXES
        self.current_target: Cell | None = None
        self.current_action: Action = Action.IDLE

        self.personality: BotPersonality | None = None
        if personality is not None:
            self.set_personality(personality)
        if config:
            self.update_config(config)

    def set_personality(self, personality: BotPersonality) -> None:
        """Troca o perfil sem herdar pesos ou alvos da personalidade anterior.

        Preserva current_action para concluir o movimento entre centros de células.
        A FSM recalcula o próximo modo na próxima decisão.
        """
        personality = BotPersonality(personality)
        self.update_config(personality_config(personality))
        self.personality = personality
        self.current_target = None
        self._attack_path = None

    def update_config(self, config: dict[str, Any]) -> None:
        """Atualiza parâmetros da FSM e dos pesos em runtime a partir de um dicionário."""
        valid_sections = {"fsm", "survive", "break_boxes", "collect", "path"}
        unknown = set(config.keys()) - valid_sections
        if unknown:
            raise ValueError(
                f"Seções de configuração desconhecidas: {sorted(unknown)}. "
                f"Use apenas: {sorted(valid_sections)}."
            )

        if "fsm" in config:
            self.fsm = replace(self.fsm, **config["fsm"])
        if "survive" in config:
            self.survive_weights = replace(self.survive_weights, **config["survive"])
        if "break_boxes" in config:
            self.break_boxes_weights = replace(
                self.break_boxes_weights, **config["break_boxes"]
            )
        if "collect" in config:
            self.collect_weights = replace(self.collect_weights, **config["collect"])
        if "path" in config:
            self.path_weights = replace(self.path_weights, **config["path"])

    def _choose_mode(
        self,
        gs: Gamestate,
        timeline: WorldTimeline,
        player_id: int,
    ) -> tuple[AgentMode, Cell | None]:
        """Decide o próximo modo da FSM e o alvo correspondente (quando aplicável)."""
        player = get_player(gs, player_id)
        enemies = get_enemies(gs, player_id)
        origin = player_cell(player)

        self._attack_path = None

        # 1. Override de emergência: célula atual em perigo -> escapa já
        if is_in_danger(player, timeline):
            return AgentMode.SURVIVE, None

        # 2. Mobilidade crítica -> recua para posição mais aberta
        if not self.fsm.enable_attack and len(safe_move_actions(timeline, player)) < self.fsm.min_safe_moves:
            target = pick_best_survive_cell(
                gs,
                timeline,
                player,
                enemies=enemies,
                weights=self.survive_weights,
                current_target=self.current_target if self.mode == AgentMode.SURVIVE else None,
            )
            return AgentMode.SURVIVE, target

        # 3. Modo covarde: inimigo muito perto -> afasta-se
        if (
            not self.fsm.enable_attack
            and enemies
            and nearest_enemy_distance(origin, enemies) <= self.fsm.coward_enemy_distance
        ):
            target = pick_best_survive_cell(
                gs,
                timeline,
                player,
                enemies=enemies,
                weights=self.survive_weights,
                current_target=self.current_target if self.mode == AgentMode.SURVIVE else None,
            )
            return AgentMode.SURVIVE, target

        # 4. ATTACK: no perfil eufórico, atacar tem prioridade sobre coleta e caixas.
        if self.fsm.enable_attack and enemies and player.active_bombs < player.bomb_capacity:
            path = self.attack_use_case.planejarAproximacao(gs, player_id, timeline)
            if path is not None:
                self._attack_path = path
                return AgentMode.ATTACK, path[-1]

        # 5. COLLECT: power-up alcançável e seguro encontrado via SearchInteligenteUseCase
        if self.fsm.enable_collect:
            collect_target = pick_best_collect_target(
                gs,
                timeline,
                player,
                search_use_case=self.search_use_case,
                enemies=enemies,
                weights=self.collect_weights,
                current_target=self.current_target if self.mode == AgentMode.COLLECT else None,
            )
            if collect_target is not None:
                return AgentMode.COLLECT, collect_target

        # 6. Sem bombas disponíveis -> joga defensivo enquanto espera a bomba explodir
        if player.active_bombs >= player.bomb_capacity:
            target = pick_best_survive_cell(
                gs,
                timeline,
                player,
                enemies=enemies,
                weights=self.survive_weights,
                current_target=self.current_target if self.mode == AgentMode.SURVIVE else None,
            )
            return AgentMode.SURVIVE, target

        # 7. Modo produtivo padrão: quebrar caixas alcançáveis
        box_target = pick_best_box_target(
            gs,
            timeline,
            player,
            enemies=enemies,
            blast_radius=player.blast_radius,
            weights=self.break_boxes_weights,
            current_target=self.current_target if self.mode == AgentMode.BREAK_BOXES else None,
        )
        if box_target is not None:
            return AgentMode.BREAK_BOXES, box_target

        # 8. Fallback: sem caixas alcançáveis -> posicionamento defensivo
        survive_target = pick_best_survive_cell(
            gs,
            timeline,
            player,
            enemies=enemies,
            weights=self.survive_weights,
            current_target=self.current_target if self.mode == AgentMode.SURVIVE else None,
        )
        return AgentMode.SURVIVE, survive_target

    def get_actions(self, state: Gamestate, player_id: int) -> list[Action]:
        player = get_player(state, player_id)
        if not player.alive:
            return [Action.IDLE]

        # Continua o movimento atual entre centros de célula para andar de forma suave
        if not is_centered(player):
            return [self.current_action]

        timeline = build_world_timeline(state)
        next_mode, next_target = self._choose_mode(state, timeline, player_id)

        self.mode = next_mode
        self.current_target = next_target

        if self.mode == AgentMode.ATTACK:
            assert self._attack_path is not None
            actions = attack_action(
                gs=state,
                player=player,
                timeline=timeline,
                attack_use_case=self.attack_use_case,
                path=self._attack_path,
            )
        elif self.mode == AgentMode.COLLECT:
            actions = collect_action(
                gs=state,
                player=player,
                timeline=timeline,
                search_use_case=self.search_use_case,
                weights=self.collect_weights,
                survive_weights=self.survive_weights,
                path_weights=self.path_weights,
                current_target=self.current_target,
            )
        elif self.mode == AgentMode.BREAK_BOXES:
            actions = break_boxes_action(
                gs=state,
                player=player,
                timeline=timeline,
                blast_radius=player.blast_radius,
                weights=self.break_boxes_weights,
                survive_weights=self.survive_weights,
                path_weights=self.path_weights,
                current_target=self.current_target,
            )
        else:
            actions = survive_action(
                gs=state,
                player=player,
                timeline=timeline,
                weights=self.survive_weights,
                path_weights=self.path_weights,
                current_target=self.current_target,
            )

        self.current_action = actions[0] if actions else Action.IDLE
        return [self.current_action]
