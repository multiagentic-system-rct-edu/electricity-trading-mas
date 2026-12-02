# Research: Implementation Options

This document lists ways to build the project and the trade-offs of each choice.

Labels used below:

- **[Required]**: comes from `docs/task.md` and must be done.
- **[Proposal]**: a suggestion from this research, not decided yet.

Terms:

- Prosumer: a house that both uses and produces electricity.
- SoC (state of charge): how full a battery is.
- Double auction: buyers send bids, sellers send asks, and the market matches them and sets a price.
- Retail price and feed-in price: what the grid charges for electricity, and what it pays for electricity sold back. Local trades only make sense at a price between the two.

Library versions were checked on 2026-12-02 (see section 6).

---

## 1. Simulation framework

This part moves time forward, produces solar output and consumption for each house, and runs the agents.

[Required] Free and open-source software only. No paid services or cloud APIs. The demo starts with one command in a Python virtual environment. Number of agents, strategy and seed are set in a config file or on the command line.

| Framework | Strengths | Weaknesses |
|---|---|---|
| Mesa 3 (Python) | The most widely used Python library for agent-based models. Repeatable runs from a seed, data collection, batch runs, a browser dashboard (SolaraViz), and event scheduling (`schedule_event`). | Agents are run by the model, so their independence must come from messages (section 2.2). Mesa 4 is in development, so pin the version. |
| SPADE (Python) | Agents run in parallel and talk over XMPP, a chat protocol. This shows "no central loop" directly. It has a built-in server, so nothing else needs installing. | Timing differs between runs, so the 10 runs per setup are hard to reproduce. Slow for large experiments. |
| JADE (Java) | Mature agent framework built on the FIPA agent-communication standard. | Java, while analysis and learning are in Python. Connecting the two adds work. |
| SimPy (Python) | Exact timing of events such as order arrivals. Small library. | No agents and no visualisation. Most of the system is written by hand. |
| Own Python code | Full control and few dependencies. | Visualisation, data collection and seeding all have to be written. |
| NetLogo | Fast prototyping, good visuals. | Weak for machine learning and Python statistics. |

Other choices:

- Time step: 15 minutes (96 steps per day) is closer to real markets. 1 hour (24 steps) is faster and enough to compare mechanisms.
- Mixed setup: one shared market and strategy core, run by Mesa for experiments and by SPADE for a demo. This gives both repeatability and real parallel agents, at the cost of maintaining two runners.

[Proposal] Mesa 3 with a simple message layer. Add SPADE only if a fully distributed demo is wanted.

---

## 2. Multi-agent system

### 2.1 Agents

[Required] At least 3 interacting agents. 10–30 houses, some with solar panels and batteries.

| Agent | Role | Status |
|---|---|---|
| House | Has its own consumption, solar panels and battery. Decides what to buy or sell from its own data and the messages it receives. | Required |
| Market | Collects bids and asks and matches them. A central matcher is acceptable because it is the mechanism being studied, not a central decision maker. | Proposal (needed for the auction) |
| Grid operator | Sets grid prices and checks line limits. Keeps physics separate from trading. | Proposal |
| Electric vehicle | A battery that is only connected at certain hours and must reach a target charge by a deadline. Adds flexible demand. | Proposal (optional) |

### 2.2 Communication

[Required] Agents decide from local information and messages, not from a central loop. A centralised version is allowed only for comparison.

| Option | Advantages | Disadvantages |
|---|---|---|
| Mailboxes in Mesa (each agent reads only its own inbox) | Repeatable, easy to test, meets the requirement | Parallelism is only simulated |
| SPADE or JADE messages | Agents really run in parallel | Hard to reproduce (section 1) |
| Agents calling each other's methods directly | Simplest | Breaks the requirement, so avoid it |

### 2.3 Coordination mechanisms

[Required] A double auction and a grid-only baseline. At least 2 mechanisms compared.

| Mechanism | Description | Status |
|---|---|---|
| Grid-only baseline | No local trading. Houses buy at the retail price and sell at the feed-in price. | Required |
| Periodic double auction | Orders are collected and matched once per time step. Possible price rules: midpoint of the last matched pair; k-double auction; McAfee rule. Under McAfee, honest bidding is the best strategy, but one trade is lost. That makes it a good test of truthful against greedy agents. | Required (the price rule is a proposal) |
| Continuous double auction | An order book. A trade happens as soon as a bid and an ask match. More realistic, but results depend on order arrival, so more runs are needed. | Proposal |
| Direct negotiation between houses (Contract Net protocol) | No market agent. Uses many messages, which makes it a useful scalability comparison. | Proposal (optional) |

### 2.4 Bidding strategies

[Required] Truthful, greedy, adaptive, and learnable pricing.

| Strategy | Idea | Status |
|---|---|---|
| Truthful | Bid the real value. A buyer bids the retail price. A seller asks the feed-in price, or the value of keeping the energy in the battery. | Required |
| Greedy | Ask more or bid less by a fixed margin, or hold energy back. | Required |
| Adaptive | Change the price after each round depending on whether the order was filled. Known methods: ZIP (Zero-Intelligence Plus), and ZI-C (random bids within limits), which is useful as a baseline. | Required (the method is a proposal) |
| Learnable pricing | Options listed below. | Required (the method is a proposal) |

Options for the learnable or decision-making part:

| Option | How it decides | Advantages | Disadvantages |
|---|---|---|---|
| Q-learning with a table | Learns which price markup works best for a given hour, battery level and last price. | Fast, easy to explain, only NumPy, repeatable. | The state description must stay coarse. |
| Roth–Erev or bandit methods (UCB, EXP3) | Tries price levels and repeats the ones that paid off. | Very light. Common in electricity-market simulations, for example the AMES model. | Uses little context, such as time of day. |
| Deep reinforcement learning (PPO or DQN via Stable-Baselines3, CleanRL or TorchRL) in a PettingZoo environment | A neural network learns a pricing policy. | Current research standard. PettingZoo is the standard interface for multi-agent learning environments. | Many agents learning at once is unstable. Training is long. Results are harder to keep consistent across 10 seeds. |
| Decision models in the style of Jev ("System One" models) | Instead of generating text, the model reads the agent's situation as text and returns, in one step, a probability for each option from a fixed list. Example: a price level from {−10 %, −5 %, 0, +5 %, +10 %}, or accept or reject an offer. | Much faster than an LLM because it generates no text. Output is always a valid option. Probabilities can be sampled with the run's seed, so runs repeat. | TypeSafe's own Jev is available only as a paid hosted API, so it is not allowed in this project. Open Qwen-based versions on Hugging Face (for example `AgentJev` on Qwen3-0.6B, licensed Apache-2.0, or `jev-qwen-decider`) can run locally. Their benchmarks are self-reported and each licence must be checked. They are not trained for energy trading, so they may need fine-tuning on simulated data. Still much slower than Q-learning. |
| LLM agents (local models via Ollama, for example Llama or Qwen) | The model writes a bid, or a negotiation message, as JSON. Ollama can force the output to match a JSON schema. | Bids can come with explanations in plain language. Suits direct negotiation between houses. Free and local. | Slowest option: one call per agent per step. Even at temperature 0, results are not fully repeatable. Hard to support conclusions with numbers. Best as an extra demo. |

[Proposal] Use Q-learning or Roth–Erev as the main learnable strategy. As an optional extra, add one model-based agent: a local Jev-style model is faster and more repeatable than an LLM. PettingZoo with PPO is another optional extra if time allows.

### 2.5 Physical model

[Required] Daily generation and consumption profiles. Line-capacity constraints.

| Part | Options | Notes |
|---|---|---|
| Solar output | pvlib (realistic sun position multiplied by a random cloud factor). A simple bell curve with noise. Real data, for example Open Power System Data (CC-BY licence). | Synthetic data is easy to control with a seed. Real data needs cleaning and a licence check. |
| Consumption | demandlib (German BDEW standard household profiles, including the 2025 update, 15-minute steps). A synthetic morning and evening peak with noise. Real data. | Scale each house by a random factor so the houses differ. |
| Battery | A simple model: SoC, charge and discharge efficiency, power and energy limits. | Decide whether the battery follows a fixed rule (store own surplus first) or the strategy controls it. |
| Electric vehicle (if used) | A battery available only while plugged in, with a target charge by a deadline. | Proposal. |
| Line limits | (a) A cap on each house connection and on the transformer. (b) A simplified DC power flow on a tree-shaped network, using NumPy and networkx. (c) A full AC power flow with pandapower. | (a) is simple and probably enough. (b) shows real network effects at low cost. (c) is the most realistic but slower. Best used only to double-check results. |
| Overload handling | Reject or reduce the trades that cause an overload, or add a congestion fee. | Energy that is cut (curtailed) is easy to report as a metric. |

---

## 3. Experiment framework

[Required]

- Compare at least 2 mechanisms using at least 3 metrics.
- Test at least 3 agent counts.
- Run at least 10 seeds per setup.
- Report mean with standard deviation or a confidence interval.
- Save raw data as CSV in `results/`, and make every plot from a script in `experiments/`.

| Task | Options | Trade-offs |
|---|---|---|
| Config | YAML checked by pydantic, plus a CLI (argparse or typer). Hydra (OmegaConf). Mesa `batch_run` parameters. | pydantic is small and rejects invalid values. Hydra handles parameter sweeps but has its own folder layout and takes time to learn. |
| Running many setups | joblib or `multiprocessing`. Hydra multirun. Mesa `batch_run`. | `batch_run` is enough for small sweeps. joblib gives more control. |
| Random seeds | NumPy `SeedSequence(seed).spawn(n)`, giving each agent its own random stream. Mesa takes a seed through the `rng` argument. | Runs stay repeatable in parallel and when the number of agents changes. |
| Storage | One CSV per run plus a combined CSV. Parquet is optional. | Save the seed and the config in every row. |
| Statistics | pandas and scipy (mean, standard deviation, 95 % confidence interval). Welch's t-test or Mann–Whitney test. | Tests show whether differences are real, as the conclusions require. |
| Plots | matplotlib or seaborn scripts that read only from `results/`. | Required. |
| Experiment tracking | None. MLflow (local). Sacred. | Probably not needed. MLflow helps only if reinforcement-learning tuning grows. |

[Proposal] Metrics (choose at least 3):

- Total cost for the community, or savings compared with the grid-only baseline
- Social welfare
- Self-sufficiency: the share of demand covered locally
- Grid import, export and peak
- Price volatility
- Line overloads, or energy cut
- Fairness of savings (Gini coefficient)
- Run time per step (for scalability)

Scalability: [Required] at least 3 sizes, for example 10, 20 and 30 houses ([Proposal] add 50 and 100). Each size is run with each mechanism and each strategy, 10 seeds each.

[Proposal] Prosumer share as a second variable: the fraction of houses with solar panels and batteries, for example 30 %, 50 % and 70 %. Research shows the benefit of a local market depends strongly on this share ([arXiv 2410.13330](https://arxiv.org/pdf/2410.13330)). It costs one config parameter and supports the required conclusions about when one mechanism is better than another. To keep the number of runs manageable, vary it at one size only (for example 20 houses).

---

## 4. Other parts needed

These parts are not in the original list but are needed for the reasons given.

| Part | Why it is needed | Options | Status |
|---|---|---|---|
| Visualisation | The task requires a live view or an animation. | Mesa SolaraViz (live, built in). A matplotlib animation saved as GIF or MP4. A Streamlit or Plotly replay. A network plot showing line loading. | Required (the tool is a proposal) |
| Core that does not depend on the framework | Market and strategy logic written as plain Python functions, for example `clear(orders) -> trades`. It can be tested on its own and reused from Mesa, SPADE or PettingZoo. | dataclasses and plain functions | Proposal |
| Tests | The task requires at least 5 automated tests. | pytest. Ideas: auction matching is correct; energy balances every step; battery stays within limits; line limits hold; the same seed gives the same result. hypothesis for randomised tests. Reference test: clear the same orders with [pymarket](https://pypi.org/project/pymarket) (MIT licence; implements the Huang et al. multi-unit double auction) and compare the trades and prices. pymarket is old and may not install on Python 3.12; if so, keep it out of the main dependencies or use a few fixed expected results instead. | Required (test content is a proposal) |
| Tooling | Pinned dependency versions, PEP 8 style, one-command setup. | uv (lock file, fast install) or pip with `requirements.txt`. ruff (style checks and formatting). pre-commit. Optional GitHub Actions. | Pinning and PEP 8 required (tools are a proposal) |
| Folder layout | Defined by the task. | `src/`, `experiments/`, `results/`, `docs/`, `tests/` | Required |
| Sanity checks | Make the results believable. | Energy in equals energy out. Prices stay between the feed-in and retail prices. With all agents truthful under McAfee, the result matches theory. | Proposal |
| README and licence | Required by the task. | README: purpose, computer requirements, installation, run commands, licence. Licence: MIT (simple, permissive) or GPL-3.0 (derived work must stay open). | Required (the licence choice is a proposal) |

---

## 5. Suggested stack (all proposals)

| Layer | Suggestion |
|---|---|
| Language and tools | Python 3.12, uv, ruff, pytest |
| Simulation | Mesa 3 with a message layer. SPADE only for an optional demo. |
| Physics | Synthetic or pvlib and demandlib profiles. Simple line limits, with pandapower optional. |
| Strategies | Truthful, greedy, ZIP (adaptive), and Q-learning or Roth–Erev (learnable). Optional: a local Jev-style model, PettingZoo with PPO, or an Ollama LLM. |
| Experiments | YAML config with pydantic, joblib for parallel runs, scipy for statistics, matplotlib or seaborn for plots |
| Visualisation | SolaraViz live view, plus a GIF export |

---

## 6. Library versions found (2026-12-02)

| Library | Latest version found | Note |
|---|---|---|
| Mesa | 3.5.4 | Mesa 4 is in pre-release. Pin `mesa<4`. |
| SPADE | 4.1.x (5.0 in beta) | Has a built-in XMPP server, started with `spade run` or from `spade.run()`. |
| PettingZoo | 1.26.1 | Supports Python 3.12–3.14. |
| Stable-Baselines3 | 2.9.0 | Requires torch 2.8 or newer. |
| pandapower | 3.4.0 | |
| demandlib | 0.2.2 (0.2.3 in pre-release) | Includes the 2025 BDEW household profiles. |
| pymarket | 0.7.6 | Test reference only. Not recently updated; check that it installs on Python 3.12. |
| Ollama | — | Can force output to match a JSON schema (`format` parameter). |
| Jev (TypeSafe) | — | Hosted API only, no public weights. Not allowed in this project; use open Qwen-based versions. |

Exact versions will be pinned in `pyproject.toml` or the lock file once the stack is chosen.
