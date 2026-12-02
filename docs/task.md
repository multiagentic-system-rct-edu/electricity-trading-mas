# Task: Local Energy Market — Agents Trade Electricity

## Description

A microgrid of 10–30 houses, some with solar panels and batteries. Agents sell surplus energy and buy missing energy from each other. This is a cyber-physical setup.

## What to Implement

- Model daily generation and consumption profiles.
- Implement a double-auction mechanism.
- Implement agent strategies: truthful, greedy, adaptive.
- Compare against a baseline where all agents trade only with the grid.
- Include learnable pricing strategies and line-capacity constraints.

## General Implementation Requirements

- The project must be a working software model of a multi-agent system.
- Only computer simulation; no physical equipment is used.
- Use only free and open-source software (Python, Mesa, SPADE, SUMO, PettingZoo, PyTorch, Ollama, NetLogo, and similar). Paid services and cloud APIs are prohibited.
- The system must contain at least 3 interacting agents and at least 2 compared coordination mechanisms (or behavior strategies).

## Code Repository Requirements

- Git repository (GitHub, GitLab, or department server).
- README must include: project purpose, computer requirements, installation, commands to run the demo and experiments, and license.
- Dependency file with pinned versions (`requirements.txt` or `pyproject.toml`).
- Directory structure: `src/`, `experiments/`, `results/`, `docs/`, `tests/`.
- Code must conform to PEP 8; functions and agent classes must be documented.
- At least 5 automated tests for key logic.

## Working Prototype

- Simulation starts with one command from README in a clean environment (Python virtual environment).
- Visualization of agent behavior in real time or as animation.
- Parameters (number of agents, strategy, initial random seed) must be set in a config file or CLI arguments, not by editing code.
- Agents must be truly autonomous: decisions based on local information and messages, not a single central loop. Exception: a centralized variant made specifically for comparison.

## Experiments

- Compare at least 2 coordination mechanisms by at least 3 quantitative metrics.
- Study scalability with at least 3 values of the number of agents.
- Run each configuration at least 10 times with different random seeds.
- Report results as mean with standard deviation or confidence interval.
- Every result plot must be reproducible by a script in `experiments/`. Raw data saved in `results/` as CSV.
- Conclusions must rely on numbers and explain why one mechanism is better and under what conditions.

## Excluded Non-Implementation Items

Report, presentation, team composition/roles, defense procedure, economic/legal sections.
