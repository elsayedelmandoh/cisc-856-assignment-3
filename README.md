# CISC 856 Assignment 3 — Implementing and Analyzing TD Algorithms

Elsayed Elmandouh - 20596379 - Reinforcement Learning - Queen's University

---

## Table of Contents

- [Overview](#overview)
- [GridWorld environment](#gridworld-environment)
- [Algorithms](#algorithms)
- [Setup](#setup)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Results](#results)
- [Report](#report)
- [Author](#author)

---

## Overview

Implementation and analysis of two fundamental TD control algorithms **SARSA** (on-policy) and **Q-learning** (off-policy) in a 10×9 GridWorld environment with walls, a start state, and a goal state.

### Algorithms implemented

| Algorithm | Type | Update rule |
|-----------|------|-------------|
| **SARSA** | On-policy TD control | `Q(s,a) += α[r + γ Q(s',a') – Q(s,a)]` |
| **Q-learning** | Off-policy TD control | `Q(s,a) += α[r + γ max<sub>a'</sub> Q(s',a') – Q(s,a)]` |

---

## GridWorld environment

A 10-column × 9-row grid with wall cells (-1), empty cells (0, reward 0), and a single goal cell (+10). The agent starts at the top-left interior and must navigate around walls to reach the goal. Bumping into a wall incurs a penalty of -5 and the agent stays in place. Reaching the goal yields +10 and resets to the start state.

- **States** - each (row, col) position on the grid
- **Actions** - up (0), right (1), down (2), left (3)
- **Rewards** - -5 for walls, +10 for goal, 0 otherwise
- **Discount factor** - γ = 0.9
- **Grid layout** (9 rows × 10 cols):

```
-1 -1 -1 -1 -1 -1 -1 -1 -1 -1
-1  S  .  .  .  . -1  .  . -1
-1  .  .  . -1  .  .  .  G -1
-1  .  .  . -1 -1  .  .  . -1
-1  .  .  . -1 -1  .  .  . -1
-1  .  .  .  .  .  .  .  . -1
-1  .  .  .  .  .  .  .  . -1
-1  .  .  .  .  .  .  .  . -1
-1 -1 -1 -1 -1 -1 -1 -1 -1 -1
```

---

## Algorithms

### SARSA (on-policy)

At each step the agent picks action *A'* from *S'* using the **same** ε-greedy policy. The update then uses *Q(S', A')* - the value of the action actually taken next. Because both the behaviour and target policies are identical, SARSA learns action values conditioned on exploration.

### Q-learning (off-policy)

The update uses **max<sub>a'</sub> Q(S', a')** - the greedy value of the best action from *S'*, regardless of what the agent actually does next. The behaviour policy remains ε-greedy (for exploration), but the target is always greedy. This decoupling lets Q-learning converge to the optimal Q* even while exploring.

---

## Setup

```bash
# clone repository
git clone https://github.com/elsayedelmandoh/cisc-856-assignment-3
cd cisc-856-assignment-3

# create environment
conda create -n cisc856 python=3.12 -y
conda activate cisc856

# install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# run main program (generates figures + prints q-tables)
python app.py

# or open the notebook
jupyter notebook notebooks/01-assignment-3.ipynb
```

### Generated outputs

| File | Description |
|------|-------------|
| `docs/02-results/sarsa_q_values.png` | Action-value functions learned by SARSA |
| `docs/02-results/sarsa_policy.png` | Greedy policy extracted from SARSA Q-table |
| `docs/02-results/qlearning_q_values.png` | Action-value functions learned by Q-learning |
| `docs/02-results/qlearning_policy.png` | Greedy policy extracted from Q-learning Q-table |
| `docs/02-results/td_epsilon_comparison.png` | Average reward vs steps for ε ∈ {0.1, 0.5, 1.0} |
| `docs/02-results/td_sarsa_vs_qlearning.png` | Direct SARSA vs Q-learning comparison at ε = 0.1 |

---

## Project structure

```
cisc-856-assignment-3/
├── app.py                      # main execution & plotting
├── README.md
├── requirements.txt            # dependencies
├── .env.example                # config template
├── .env                        # local config
├── .gitignore
├── src/
│   ├── config/
│   │   └── config.py           # pydantic settings (alpha, gamma, epsilons, etc.)
│   └── utils/
│       ├── environment.py      # Grid world, Action enum, run_experiment
│       ├── sarsa_agent.py      # SARSA agent (on-policy TD control)
│       ├── q_learning_agent.py # Q-learning agent (off-policy TD control)
│       ├── rewards.py          # epsilon comparison & plotting
│       └── visualizations.py   # value/policy visualization helpers
├── notebooks/
│   └── 01-assignment-3.ipynb   # notebook version (imports from src/)
└── docs/
    ├── 01-assignment/          # assignment spec (pdf + md)
    ├── 02-results/             # generated figures
    └── 03-deliverables/
        ├── 01-report.md        # full report
        ├── 01-report.pdf
        ├──2-ai-usage.md        # AI usage disclosure
        └── 02-ai-usage.pdf
```

---

## Results

### Single-run reward (ε = 0.1, 100k steps)

| Algorithm | Mean reward |
|-----------|-------------|
| SARSA     | 0.56        |
| Q-learning | 0.94       |

Q-learning achieves higher average reward because its off-policy update converges to the optimal Q* directly, while SARSA's on-policy update learns a policy that remains exploration-conditioned.

### Epsilon comparison

The epsilon-sweep experiment (ε = 0.1, 0.5, 1.0) reveals:

- **ε = 0.1** - Best overall performance for both algorithms. Low exploration means the agent spends most of its time exploiting learned values, leading to faster convergence and higher reward.
- **ε = 0.5** - Moderate exploration slows convergence. The agent takes random actions half the time, accumulating more wall penalties.
- **ε = 1.0** - Fully random behaviour. Neither algorithm can converge meaningfully; reward hovers near zero.

### Figures

| SARSA action-values | Q-learning action-values |
|:---:|:---:|
| ![SARSA Q-values](docs/02-results/sarsa_q_values.png) | ![Q-learning Q-values](docs/02-results/qlearning_q_values.png) |

| SARSA policy | Q-learning policy |
|:---:|:---:|
| ![SARSA policy](docs/02-results/sarsa_policy.png) | ![Q-learning policy](docs/02-results/qlearning_policy.png) |

| Epsilon comparison | SARSA vs QL |
|:---:|:---:|
| ![Epsilon comparison](docs/02-results/td_epsilon_comparison.png) | ![SARSA vs Q-learning](docs/02-results/td_sarsa_vs_qlearning.png) |

---

## Report

Full report at [`docs/03-deliverables/01-report.pdf`](docs/03-deliverables/01-report.pdf).

---

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
