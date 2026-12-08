# 💣 DynamiteMan — Agentes Autônomos de IA em Arena Bomberman

> Projeto Final da disciplina **Introdução à Inteligência Artificial (IMD3001)** — UFRN / IMD.

Implementação completa de um jogo de arena estilo **Bomberman** em **Python 3.12 + Pygame**, construído sob **Arquitetura Hexagonal (Ports & Adapters)** para desenvolver, comparar e demonstrar ao vivo diferentes paradigmas de Inteligência Artificial: **Agente Determinístico Baseado em Objetivos (FSM + A\* Temporal Ponderado + Busca de Power-ups)** e **Agente de Aprendizado por Reforço Híbrido (Q-Learning Tabular + Action Masking Temporal + Diagrama de Voronoi em Grafo + Perfis de Recompensa)**.

---

## 📑 Sumário

1. [Objetivo do Projeto e Contextualização](#-1-objetivo-do-projeto-e-contextualização)
2. [Modelagem PEAS e Propriedades do Ambiente](#-2-modelagem-peas-e-propriedades-do-ambiente)
3. [Arquitetura do Sistema e dos Agentes](#-3-arquitetura-do-sistema-e-dos-agentes)
4. [Métodos de Inteligência Artificial Utilizados](#-4-métodos-de-inteligência-artificial-utilizados)
5. [Implementação, Regras do Jogo e Ambiente](#-5-implementação-regras-do-jogo-e-ambiente)
6. [Métricas de Desempenho, Testes e Validação](#-6-métricas-de-desempenho-testes-e-validação)
7. [Limitações, Dificuldades e Melhorias Futuras](#-7-limitações-dificuldades-e-melhorias-futuras)
8. [Como Executar e Guia de Demonstração Ao Vivo](#-8-como-executar-e-guia-de-demonstração-ao-vivo)

---

## 🎯 1. Objetivo do Projeto e Contextualização

Jogos de arena no estilo *Bomberman* oferecem um problema clássico e desafiador para Inteligência Artificial:

- **Decisão em tempo real (60 FPS):** cada agente precisa planejar rotas, prever explosões futuras e reagir a adversários dentro de um orçamento máximo de **16,67 ms/frame**.
- **Risco atrasado e acoplado no tempo:** bombas explodem após `120 ticks` (`2 s`) e disparam **reações em cadeia** instantâneas. Uma célula segura agora pode ser fatal em 15 ticks — e uma caixa que bloqueia um corredor agora pode virar passagem após uma explosão.
- **Múltiplos objetivos concorrentes:** sobreviver, destruir caixas, coletar *power-ups*, evitar encurralamento espacial, escapar do fechamento do mapa (*Sudden Death*) e eliminar oponentes.

O objetivo do **DynamiteMan** é projetar um motor desacoplado de jogo e comparar empiricamente **agentes determinísticos (busca heurística + máquina de estados)** contra **agentes treinados por Aprendizado por Reforço (Q-Learning com diferentes funções de recompensa e noção territorial via Voronoi)**, avaliando eficácia tática, especialização comportamental e custo computacional.

---

## 🧩 2. Modelagem PEAS e Propriedades do Ambiente

### Modelagem PEAS

| Dimensão | Especificação no DynamiteMan |
| :--- | :--- |
| **P — Performance (Medida de Desempenho)** | Vitória (último sobrevivente), taxa de sobrevivência, eliminação de oponentes, destruição de caixas, coleta de *power-ups*, controle de território (Voronoi), ausência de autodestruição e latência de decisão abaixo de `16,67 ms` (60 FPS). |
| **E — Environment (Ambiente)** | Arena 2D em grade `9×9` (coordenadas contínuas `float` no motor), paredes de concreto indestrutíveis, caixas destrutíveis (geradas aleatoriamente), *power-ups* (`BOMB_UP`, `FIRE_UP`, `SPEED_UP`), bombas com pavio de `120 ticks`, fogo temporário, *Sudden Death* em espiral e até 4 agentes simultâneos. |
| **A — Actuators (Atuadores)** | 6 ações discretas via contrato `Controller.get_actions()` → `Action.UP`, `Action.DOWN`, `Action.LEFT`, `Action.RIGHT`, `Action.BOMB`, `Action.IDLE`. |
| **S — Sensors (Sensores)** | Leitura completa do objeto `Gamestate` a cada tick: matriz `grid_walls`, matriz de fogo `flames_grid`, lista de bombas ativas (`pos`, `fuse_ticks`, `blast_radius`), estado de todos os jogadores (`pos`, `alive`, `speed`, `bomb_capacity`, `blast_radius`) e estado do *Sudden Death*. |

### Classificação do Ambiente (Russell & Norvig)

| Propriedade | Classificação | Justificativa no Projeto |
| :--- | :--- | :--- |
| **Observabilidade** | Totalmente observável | Todo agente recebe o `Gamestate` integral (mapa, bombas, fogo e posições). |
| **Número de Agentes** | Multiagente competitivo | Até 4 jogadores disputando sobrevivência e espaço na mesma arena. |
| **Determinismo** | Quase-determinístico / Estocástico | Física e explosões são determinísticas; o *drop* de *power-ups* e o mapa inicial aleatório introduzem estocasticidade, além das ações simultâneas dos demais agentes. |
| **Episodicidade** | Sequencial | Plantar uma bomba ou entrar num corredor afeta diretamente estados e sobrevivência muitos ticks à frente. |
| **Dinamicidade** | Dinâmico (tempo real, 60 Hz) | Pavios, chamas, adversários e *Sudden Death* avançam continuamente a cada tick. |
| **Espaço de Estados** | Contínuo no motor / Discretizado na IA | Posição em `float` (`0.0..8.0`) com *Corner Sliding*; agentes raciocinam sobre a grade `9×9` e `WorldTimeline` discreta em ticks. |

---

## 🏗️ 3. Arquitetura do Sistema e dos Agentes

![High-Level Architecture](./docs/images/high-level-archtecture.svg)

O sistema adota **Arquitetura Hexagonal (Ports & Adapters)**: o motor de regras (`core/commands/gamerules.py`) desconhece completamente se o controlador de um jogador é humano (`Human`), uma Máquina de Estados (`DeterministicAgent`) ou uma política treinada (`QLearningAgent`). Todos implementam a mesma porta abstrata `Controller.get_actions(state: Gamestate, player_id: int) -> list[Action]`.

### Fluxo de Decisão Compartilhado e Hierarquia dos Agentes

```mermaid
flowchart LR
    GS["Gamestate (60 Hz)"] --> TL["WorldTimeline (Simulação Temporal + Reação em Cadeia)"]
    GS --> VOR["Voronoi em Grafo (Multi-Source Dijkstra)"]

    subgraph DET["Agente Determinístico (FSM + A*)"]
        D1["Seleção de Modo: SURVIVE / ATTACK / COLLECT / BREAK_BOXES"]
        D2["Pontuação de Alvos + Histerese"]
        D3["A* Temporal Ponderado + Busca de Power-ups + Ataque Eufórico"]
        D1 --> D2 --> D3
    end

    subgraph QL["Agente Q-Learning Híbrido"]
        Q1["Action Masking (get_safe_actions + can_plant_safely)"]
        Q2["Guarda Voronoi (área <= 4: FUGIR / BOMBA / CAIXA)"]
        Q3["Detector de Loop + Breakout via A* Temporal"]
        Q4["Política Q-Table (7 ou 8 features -> argmax seguro)"]
        Q1 --> Q2 --> Q3 --> Q4
    end

    TL --> DET
    TL --> QL
    VOR --> QL
    DET --> ACT["Action (UP/DOWN/LEFT/RIGHT/BOMB/IDLE)"]
    QL --> ACT
```

### Estrutura do Repositório

```text
DynamiteMan/
├── agents/
│   ├── utils.py                     # WorldTimeline (explosões/reações em cadeia), vizinhos, ticks_per_cell
│   ├── pathfinding.py               # A* espaço-temporal, find_escape_path, safe_move_actions, can_safely_plant_at, check_mate
│   ├── tests.py                     # 18 testes de WorldTimeline, A* temporal e Action Masking
│   ├── deterministic/
│   │   ├── agent.py                 # DeterministicAgent (FSM com set_personality e update_config em runtime)
│   │   ├── modes.py                 # Modos SURVIVE, ATTACK, BREAK_BOXES e COLLECT
│   │   ├── personalities.py         # Perfis centralizados (BotPersonality: Equilibrado, Covarde, Destruidor, Eufórico)
│   │   ├── scoring.py               # Heurísticas de avaliação de células, caixas e penalidades de rota
│   │   ├── tests.py                 # 15 testes da FSM, modos, scoring e A* ponderado
│   │   ├── test_euphoric_fsm.py     # Testes do modo ATTACK / personalidade Eufórico
│   │   └── test_personalities.py    # Testes de troca de personalidades e seleção individual de bots
│   ├── inteligence/                 # Busca de power-ups (SearchInteligenteUseCase) e ataque eufórico (EuphoricAttackUseCase)
│   ├── qlearning/
│   │   ├── qlearning.py             # QLearningAgent (Q-Table, Bellman, Voronoi runtime, anti-loop, hot-swap)
│   │   ├── rl_utils.py              # encode_state (7/8 features), get_safe_actions, 6 REWARD_PROFILES, compute_reward
│   │   ├── voronoi.py               # Voronoi em grafo (Multi-Source Dijkstra), is_cornered, best_territory_action
│   │   ├── test_voronoi.py          # 5 testes unitários do Voronoi em grafo
│   │   └── test_rewards.py          # 3 testes dos 6 perfis de recompensa e invariantes anti-reward hacking
│   └── qtable*.pkl                  # 6 políticas Q-Learning treinadas (padrão + 5 personalidades)
├── core/
│   ├── commands/
│   │   ├── gamerules.py             # Motor contínuo, Corner Sliding, bombas, power-ups e Sudden Death
│   │   └── mapgen.py                # Gerador de mapas aleatórios preservando spawns e pilares
│   ├── controllers/human.py         # Controlador Human (teclado) e IdleController
│   ├── entities/                    # Entidades Player e Bomb
│   ├── gateways/graphic.py          # Renderizador Pygame com skins P1–P4 e HUD lateral (250px)
│   ├── ports/controller.py          # Interface abstrata Controller
│   ├── vos/                         # Value Objects: Action, Direction, Gamestate, Position, Wall
│   └── tests/tests.py               # 15 testes do motor, clone(), power-ups e Sudden Death
├── docs/images/                     # Diagrama de arquitetura em SVG
├── src/                             # Sprites pixel-art 60×60 (p1..p4 × 4 direções), bombas, explosões e tiles
├── main.py                          # Jogo principal (60 FPS, presets FSM nas teclas 1–4 e F1–F4, HUD lateral)
├── debug_voronoi.py                 # Visualizador Voronoi + comandos ao vivo ([B], [V], [Q], [R])
├── train.py                         # Treinamento headless do Q-Learning (--profile, --voronoi, --episodes)
├── benchmark.py                     # Suite de métricas, ablação de Voronoi e micro-benchmark de latência
├── tournament.py                    # Torneios 1v1 paralelos Round-Robin (QL×QL, FSM×FSM e QL×FSM)
└── requirements.txt                 # pygame==2.6.1
```

---

## 🧠 4. Métodos de Inteligência Artificial Utilizados

### 4.1. Infraestrutura Espaço-Temporal Compartilhada (`WorldTimeline` + A\* Temporal)
- **`WorldTimeline` (`agents/utils.py`):** simula o futuro das bombas atuais, reações em cadeia, destruição de caixas e blocos iminentes do *Sudden Death* tick a tick, respondendo em tempo constante se uma célula `(x, y)` estará segura no intervalo `[t_inicio, t_fim]`.
- **A\* Espaço-Temporal (`agents/pathfinding.py`):** busca no grafo de estados `(célula, tick)` — permite esperar o fogo apagar ou uma caixa explodir antes de avançar, calcula rotas de fuga (`find_escape_path`), fornece **Action Masking** (`safe_move_actions`) e detecta armadilhas fatais (`check_mate`).

### 4.2. Agente Determinístico (`DeterministicAgent` — FSM + A\* Ponderado)
- **Máquina de Estados Finitos (`AgentMode`):** alterna dinamicamente entre:
  - **`SURVIVE`**: acionado em perigo imediato, quando há menos de `min_safe_moves` saídas seguras ou quando um inimigo está a `<= coward_enemy_distance` células.
  - **`ATTACK`**: ativado no perfil *Eufórico* (`enable_attack=True`) via `EuphoricAttackUseCase` — prioriza aproximação de inimigos alcançáveis e plantio de bombas usando o raio real da bomba somente quando há rota de fuga prevista.
  - **`COLLECT`**: busca *power-ups* alcançáveis via `SearchInteligenteUseCase` quando há vantagem de distância.
  - **`BREAK_BOXES`**: avalia posições candidatas por número de caixas atingidas, distância, vizinhos livres e histerese de alvo (evitando troca errática de objetivo e validando rota de fuga prevista via `can_safely_plant_at`).
- **A\* Ponderado por Risco:** penaliza rotas adjacentes a inimigos, zonas de perigo futuro e becos sem saída.
- **4 Personalidades em Runtime (`agents/deterministic/personalities.py` + `main.py`, teclas `F1`–`F4` e `1`–`4`):** `Equilibrado`, `Ultra Covarde`, `Destruidor de Caixas` e `Eufórico` (ataque prioritário), aplicadas via `DeterministicAgent.set_personality()` sem herdar pesos do perfil anterior.

### 4.3. Agente de Aprendizado por Reforço Híbrido (`QLearningAgent`)
- **Q-Learning Tabular com Action Masking:** atualiza a tabela $Q(s, a)$ pela equação de Bellman restrita às ações seguras $A_{\text{seguras}}(s')$:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \left[r + \gamma \max_{a' \in A_{\text{seguras}}(s')} Q(s', a') - Q(s, a)\right]$$

- **Abstração Egocêntrica de Estados (`encode_state`):** em vez de indexar bilhões de configurações do grid `9×9`, comprime o estado em **8 features locais** (`can_step_safely[4]`, `in_danger`, `escape_dir`, `enemy_dir`, `enemy_in_blast`, `near_box`, `plant_ok`, `cornered`) — mantendo cada política aprendida entre **1.618 e 2.259 estados** (`124–173 KB`).
- **Execução por Macro-Passos:** decide apenas ao centralizar na célula (`is_centered`), mantendo o movimento entre blocos para evitar decisões redundantes no meio de um tile.
- **6 Perfis de Recompensa (`REWARD_PROFILES` em `rl_utils.py`):** `padrao`, `assassino`, `pacifista`, `minerador`, `estrategista` e `pirotecnico`. Todos calibrados com **invariantes anti-*Reward Hacking*** (`approach + retreat < 0`, `escape_danger + enter_danger < 0`, `voronoi_escape + voronoi_cornered < 0`) para impedir loops infinitos de pontuação.
- **Detector de Loop + Breakout (`_plan_breakout`):** se o agente visitar `<= 3` células distintas nos últimos `8` macro-passos (impasse atrás de pilares de concreto), executa um contorno de até `4` passos via A\* temporal (`find_action_sequence`).

### 4.4. Diagrama de Voronoi em Grafo (`voronoi.py`)
- **Multi-Source Dijkstra ponderado pela velocidade (`ticks_per_cell`):** propaga simultaneamente a partir de todos os jogadores vivos, respeitando paredes, caixas, bombas e fogo (e atravessando *power-ups*). Jogadores com `POWERUP_SPEED_UP` expandem território mais rápido; empates exatos de chegada formam a fronteira (`owner = 0`).
- **Integração em 3 níveis:** (1) feature `cornered` (`área <= 5`) no estado da Q-Table, (2) *reward shaping* de fuga de cerco e encurralamento de rivais no treino, e (3) guarda tático em tempo real (`área <= 4`), usando `voronoi_advantage = minha_área - maior_área_inimiga` (imune à distorção de paridade Manhattan) para escolher a melhor rota de escape.

---

## ⚙️ 5. Implementação, Regras do Jogo e Ambiente

- **Motor contínuo a 60 FPS (`core/commands/gamerules.py`):** movimento em `float` com **Corner Sliding** (deslizamento automático em quinas até 45% desalinhado) e travessia livre entre jogadores.
- **Bombas e explosões:** pavio padrão de `120 ticks` (`2 s`), alcance base de `2` células em cruz, bloqueio por concreto, destruição da primeira caixa em cada direção e **reação em cadeia** no mesmo tick.
- **Mapas aleatórios (`core/commands/mapgen.py`):** gera caixas (`box_density = 0.6`) preservando automaticamente os pilares de concreto e os 4 cantos seguros de *spawn*.
- **Power-ups reais (`Wall.POWERUP_*`):** 40% de chance ao quebrar caixa de dropar `BOMB_UP` (+1 bomba simultânea), `FIRE_UP` (+1 raio de explosão) ou `SPEED_UP` (+velocidade).
- **Sudden Death em espiral (`SuddenDeathConfig`):** após `45 s`, blocos de concreto caem em espiral acelerando a cada anel fechado (`speedup_factor = 0.85`), forçando o desfecho da partida.
- **Interface e Identidade Visual (`core/gateways/graphic.py`):**
  - **4 Skins pixel-art distintas (60×60):** **P1** Branco/Vermelho (Humano), **P2** Azul/Amarelo (Q-Learning), **P3** Dourado/Verde (Determinístico FSM) e **P4** Roxo/Ciano (Q-Learning).
  - **HUD lateral (250 px):** relógio, contagem regressiva do *Sudden Death* e cartões em tempo real de cada jogador (status, bombas, alcance, velocidade e modo ativo da FSM).

---

## 📊 6. Métricas de Desempenho, Testes e Validação

Todos os dados abaixo foram coletados de forma reproduzível via `unittest`, `benchmark.py` e `tournament.py` na branch atual.

### 6.1. Validação Estrutural — 56 Testes Unitários (`0,190 s` — 100% `OK`)

| Suíte | Testes | Cobertura |
| :--- | :---: | :--- |
| `core/tests/tests.py` | 15 | Física contínua, *Corner Sliding*, reação em cadeia, isolamento de `clone()`, mapa aleatório, *power-ups* e *Sudden Death*. |
| `agents/tests.py` | 18 | Equivalência tick-a-tick da `WorldTimeline`, A\* temporal, fuga de bombas/fogo, *Action Masking* e `check_mate`. |
| `agents/deterministic/tests.py` | 15 | Transições da FSM, histerese, coleta de *power-ups*, fuga de *Sudden Death* e A\* ponderado. |
| `agents/qlearning/test_voronoi.py` | 5 | Particionamento simétrico, fronteira, detecção de cerco, fuga de canto e fechamento de corredor. |
| `agents/qlearning/test_rewards.py` | 3 | Integridade dos 6 perfis, invariantes anti-*Reward Hacking* e divergência `assassino` vs. `pacifista`. |

### 6.2. Especialização das 6 Q-Tables Treinadas (Prova do *Reward Shaping*)

| Perfil (`.pkl`) | Estados | Tamanho | `% BOMB` geral | `% BOMB` c/ inimigo | `% BOMB` c/ caixa | `% Fuga = escape_dir` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`padrao`** | 1.618 | 124,2 KB | 11,6% | **72,2%** | 49,5% | **61,4%** |
| **`assassino`** | 2.236 | 170,7 KB | 8,4% | **61,3%** | 15,8% | 27,0% |
| **`minerador`** | 2.183 | 166,6 KB | 13,1% | 39,8% | **76,9%** | 55,8% |
| **`pacifista`** | 1.727 | 132,0 KB | **0,9%** | **0,0%** | 4,3% | 35,6% |
| **`estrategista`** | 2.259 | 172,5 KB | 14,1% | 59,3% | 62,5% | 45,2% |
| **`pirotecnico`** | 2.234 | 170,5 KB | **16,8%** | 46,1% | 65,5% | 53,1% |

### 6.3. Baseline (vs. 3 `RandomWalkBot`, `N = 20` mapas pareados) e Ablação do Voronoi

| Agente | Vitória | Duração | Bombas/j | Caixas/j | PowerUp/j | Voronoi/j | Decisão (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QL: Padrão (Voronoi ON)** | **95,0%** | 44,9 s | 25,5 | 23,8 | 5,8 | 5,7 | 0,553 | 1,340 |
| **QL: Padrão (Voronoi OFF)** | **100,0%** | 43,3 s | 23,0 | 22,4 | 6,0 | 0,0 | 0,523 | 1,495 |
| **QL: Minerador (Voronoi ON)** | **95,0%** | 47,6 s | 23,3 | **26,2** | **6,5** | 5,2 | 0,626 | 1,435 |
| **FSM: Equilibrado** | **90,0%** | 48,3 s | 7,4 | 19,8 | 4,7 | — | 3,083 | 5,958 |
| **QL: Assassino (Voronoi ON)** | **80,0%** | 48,6 s | 18,9 | 20,0 | 3,2 | 5,2 | 0,673 | 1,588 |
| **QL: Pacifista (Voronoi ON)** | **80,0%** | 51,5 s | **3,1** | 13,8 | 0,9 | 3,3 | 0,432 | 1,258 |

> *Nota sobre a ablação:* contra `RandomWalkBot` (que não planta bombas), `95%` vs. `100%` é empate técnico de 1 partida em 20 (a única derrota veio de `blast_radius = 5` no *action masking*, detalhado na Seção 7). Em arenas competitivas multiagente, o guarda de Voronoi intervém cerca de **8× por partida** com custo desprezível (`+0,03 ms`).

### 6.4. Torneio 1v1 Completo — 6 Perfis Q-Learning × 3 Perfis FSM (`276` partidas, lados alternados)

| Agente | Torneio Interno (V-E-D) | Cruzamento QL × FSM (V-E-D) | Vit. no Cruzamento | Principal Destaque |
| :--- | :---: | :---: | :---: | :--- |
| **QL: Estrategista** | `20-11-19` (40%) | **`6-11-1`** | **33,3%** | Melhor vs. FSM (controle Voronoi) |
| **QL: Minerador** | `22-12-16` (44%) | **`6-11-1`** | **33,3%** | Melhor vs. FSM + mais power-ups (`5,6/j`) |
| **QL: Pacifista** | `16-9-25` (32%) | `5-11-2` | 27,8% | Mínimo de bombas (`5,6–8,7/j`) |
| **QL: Padrão** | `23-3-24` (46%) | `4-12-2` | 22,2% | Equilibrado (`72,2%` bomba c/ inimigo) |
| **QL: Pirotécnico** | `21-7-22` (42%) | `4-12-2` | 22,2% | Maior volume de bombas (`31–43/j`) |
| **QL: Assassino** | **`25-4-21` (50%)** | `3-14-1` | 16,7% | **1º no QL×QL** (mais letal no 1v1) |
| **FSM: Destruidor** | `0-10-2` (0%) | **`7-18-11`** | **19,4%** | Melhor FSM vs. QL (`40,3%` `BREAK_BOXES`) |
| **FSM: Equilibrado** | `0-10-2` (0%) | `2-28-6` | 5,6% | Maior sobrevivência (`61,6 s`) e `7,9` power-ups/j |
| **FSM: Covarde** | **`4-8-0` (33%)** | `0-25-11` | **0,0%** | Invicto no FSM×FSM, mas `0` vitórias vs. QL |

> **Placar Agregado QL × FSM (`108` jogos):** **Q-Learning `28` (`25,9%`)** × **FSM `9` (`8,3%`)** | **Empates (*Sudden Death*): `71` (`65,7%`)** — todos os 6 perfis de Q-Learning tiveram saldo positivo contra a FSM.

### 6.5. Arenas 4-Way (4 Jogadores Simultâneos, Cantos Rotacionados)

**Arena 4-Way Q-Learning (`N = 24`):** **Padrão `25,0%`** > **Pacifista `20,8%`** > **Assassino `16,7%`** > **Minerador `12,5%`** (`25,0%` empates; Voronoi acionado `7,7–8,3×/partida`).

**Arena 4-Way Híbrida em Grande Amostra (`N = 450` partidas):**

| Pos. | Agente | Vitórias | % Total (`N = 450`) | % das Decisivas (`N = 108`) |
| :---: | :--- | :---: | :---: | :---: |
| **1º** | **QL: Assassino** | **33** | **7,3%** *(±2,4%)* | **30,6%** |
| **2º** | **QL: Pacifista** | **32** | **7,1%** *(±2,4%)* | **29,6%** |
| **3º** | **FSM: Equilibrado** | **24** | **5,3%** *(±2,1%)* | **22,2%** |
| **4º** | **QL: Padrão** | **19** | **4,2%** *(±1,9%)* | **17,6%** |

> Das `108` partidas decisivas (`24,0%`), os 3 agentes Q-Learning venceram `84` (`77,8%`, média de `28,0` vitórias/agente) contra `24` da FSM (`22,2%`); `342` (`76,0%`) empataram no fechamento simultâneo do *Sudden Death*.

### 6.6. Desempenho Computacional (Orçamento 60 FPS = `16,67 ms/frame`)

| Componente | Latência Média | P95 | % do orçamento de 60 FPS |
| :--- | :---: | :---: | :---: |
| `build_world_timeline()` (300 amostras) | `0,0174 ms` | `0,0334 ms` | `0,2%` |
| `compute_voronoi()` (300 amostras) | `0,0341 ms` | `0,0621 ms` | `0,4%` |
| `QLearningAgent` (Voronoi ON — decisão) | `0,55–0,93 ms` | `1,34–2,26 ms` | `~5–14%` |
| `DeterministicAgent` (FSM + A\* — decisão) | `2,92–3,08 ms` | `5,39–5,96 ms` | `~18–36%` |

---

## ⚠️ 7. Limitações, Dificuldades e Melhorias Futuras

### Dificuldades Superadas Durante o Desenvolvimento
- **Explosão combinatória do tabuleiro:** resolvida com a abstração egocêntrica de 7/8 features, reduzindo a Q-Table para ~2.000 estados.
- ***Reward Hacking* e bots passivos:** no início, contra bots que se explodiam sozinhos, o Q-Learning aprendia a ficar parado no canto. Corrigido com `RandomWalkBot` não-suicida, custo negativo por passo, punição de timeout e invariantes de soma negativa no *reward shaping*.
- **Oscilação infinita em volta de pilares (1v1):** resolvida com janela `recent_cells` + `breakout_plan` via A\* temporal.
- **Paridade Manhattan no Voronoi:** empates alternados em distância par/ímpar corrigidos com `voronoi_advantage = minha_área - maior_área_inimiga`.

### Limitações Atuais e Melhorias Futuras
1. **Modo `ATTACK` na FSM Determinística:** a FSM da raiz possui apenas `SURVIVE`, `BREAK_BOXES` e `COLLECT` (o protótipo ofensivo/eufórico ainda está isolado em branch/subpasta), explicando o alto índice de empates no *Sudden Death* (`65–83%`) quando enfrenta bots defensivos.
2. **Raio de explosão dinâmico no *Action Masking* do RL:** `can_plant_safely()` e `is_enemy_in_blast_line()` em `agents/qlearning/rl_utils.py` ainda simulam `DEFAULT_BOMB_RADIUS = 2`; atualizar para `player.blast_radius` evitará autodestruições raras quando o agente acumula múltiplos `POWERUP_FIRE_UP` (`blast_radius >= 4`).
3. **Treinamento por *Self-Play* e *Curriculum Learning*:** treinar o Q-Learning contra o `DeterministicAgent` e versões anteriores de si mesmo (além de `RandomWalkBot`) aumentará a qualidade tática em *late-game*.
4. **Aproximação por Rede Neural (DQN / PPO):** permitirá incorporar posições exatas de múltiplos inimigos, *power-ups* e anéis do *Sudden Death* sem depender de discretização manual.
5. **Limpeza de diretório:** consolidar o protótipo da pasta `engine/DynamiteMan/` (commit duplicado) na raiz do projeto.

---

## 🚀 8. Como Executar e Guia de Demonstração Ao Vivo

### Instalação

```bash
# 1. Crie e ative o ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instale as dependências
pip install -r requirements.txt
```

### 1) Jogar ou Demonstrar o Jogo Principal (`main.py`)
```bash
python main.py
```
- **Player 1 (Branco), Player 2 (Azul) e Player 4 (Roxo):** `QLearningAgent` (`qtable_assassino.pkl`, `qtable_pirotecnico.pkl` e `qtable.pkl` — descomente `Human()` em `main.py` para jogar com P1 via `W/A/S/D` ou `Setas` + `ESPAÇO`).
- **Player 3 (Dourado):** `DeterministicAgent` (FSM + A\*, iniciando com personalidade `BotPersonality.EUPHORIC`).
- **Atalhos ao vivo:** `R` reinicia preservando personalidades | `F1` seleciona todos os bots determinísticos, `F2`/`F3`/`F4` selecionam P2/P3/P4 | `1` *Equilibrado* | `2` *Ultra Covarde* | `3` *Destruidor de Caixas* | `4` *Eufórico* (ataque prioritário) | `P` imprime telemetria da FSM no terminal.

### 2) Demonstração Visual de Voronoi e Troca de Personalidades Q-Learning (`debug_voronoi.py`)
```bash
python debug_voronoi.py
# Ou já iniciando com um perfil específico / sem Voronoi:
python debug_voronoi.py -q agents/qtable_assassino.pkl
python debug_voronoi.py --no-voronoi
```
- **`[B]`** liga/desliga o algoritmo de **Voronoi na IA** em tempo real (sem reiniciar a partida).
- **`[V]`** liga/desliga o **mapa colorido de territórios** no chão.
- **`[Q]`** alterna ao vivo entre todas as Q-Tables em `agents/*.pkl` (`padrao`, `assassino`, `estrategista`, `minerador`, `pacifista`, `pirotecnico`).
- **`[R]`** reinicia a arena.

### 3) Treinar Novos Perfis Q-Learning (`train.py`)
```bash
# Treinar qualquer um dos 6 perfis (salva automaticamente em agents/qtable_<perfil>.pkl)
python train.py --profile assassino -e 5000
python train.py --profile pacifista -e 5000
python train.py --profile minerador -e 5000
python train.py --profile estrategista -e 5000
python train.py --profile pirotecnico -e 5000

# Treinar versão sem Voronoi para ablação
python train.py --no-voronoi -q agents/qtable_sem_voronoi.pkl -e 5000
```

### 4) Reproduzir Testes Unitários e Benchmarks
```bash
# Executar todos os testes unitários
python -m unittest core/tests/tests.py agents/tests.py agents/deterministic/tests.py agents/deterministic/test_euphoric_fsm.py agents/deterministic/test_personalities.py agents/qlearning/test_voronoi.py agents/qlearning/test_rewards.py -v

# Benchmark de Q-Tables, ablação de Voronoi, arenas 4-Way e latência (60 FPS)
python benchmark.py

# Torneios 1v1 completos em paralelo (QL×QL, FSM×FSM e QL×FSM)
python tournament.py
```

---

## 👥 Equipe

Projeto desenvolvido na disciplina **Introdução à Inteligência Artificial (IMD3001)** por:
- **Abner Torres**
- **Alison Soares Martins**
- **Pedro Nascimento**
