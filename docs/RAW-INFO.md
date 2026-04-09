Automated Aviation Control Environment (AACE)


AACE is a high-fidelity, real-world aviation operations environment built for the OpenEnv Hackathon. It simulates airport and terminal-area control decisions under realistic operational constraints, enabling AI agents to learn and be evaluated through the standard `step()`, `reset()`, and `state()` interface required by OpenEnv.

This environment is designed around real operational problems humans handle daily in aviation systems, including runway allocation, arrival sequencing, delay management, weather disruption handling, fuel-critical prioritization, and emergency response coordination. It is not a toy problem and is intentionally structured as a practical benchmark for agent evaluation in safety-critical systems.

-------------------------------------------------------------------------------------

Why AACE?

Modern aviation operations require continuous decision-making under tight safety, timing, and resource constraints. Controllers and operations teams must balance throughput, runway capacity, changing weather, delay minimization, and emergency handling in real time. Despite this, there are very few agent environments that model aviation control in a reproducible, benchmark-friendly way.

AACE fills that gap by providing:

- a realistic environment for evaluating decision-making agents
- deterministic tasks with increasing difficulty
- shaped rewards across the full trajectory instead of only terminal outcomes
- measurable aviation-relevant KPIs
- a deployable OpenEnv-compliant benchmark suitable for Hugging Face Spaces and reproducible baseline inference

-------------------------------------------------------------------------------------

Real-World Utility

AACE is designed to reflect workflows relevant to:

- Air Traffic Control (ATC)
- Airport surface and runway operations
- Airline Operations Control (AOC)
- arrival management and disruption handling systems
- decision-support research for aviation safety and efficiency

Potential daily-use relevance includes:

- evaluating AI copilots for traffic prioritization
- benchmarking conflict-aware sequencing agents
- stress-testing runway allocation policies
- simulating weather and congestion response strategies
- studying safety-first autonomous decision systems

-------------------------------------------------------------------------------------

OpenEnv Compliance

AACE is built to satisfy the required OpenEnv interface and submission structure:

- typed `Observation`, `Action`, and `Reward` models
- `step(action)` returning observation, reward, done, and info
- `reset()` returning an initial observation
- `state()` returning the full current environment state
- `openenv.yaml` metadata file
- at least 3 tasks with deterministic graders scoring from `0.0` to `1.0`
- baseline `inference.py` in the project root
- Docker-based execution
- Hugging Face Space deployment target
- README containing environment description, action/observation spaces, tasks, setup, and baseline details

-------------------------------------------------------------------------------------

Core Design Goal

AACE is intentionally built as a safety-critical, efficiency-aware, multi-objective control benchmark.

The agent must learn to optimize across multiple competing objectives:

- maintain safety separation
- land aircraft without creating conflict
- minimize avoidable delays
- protect low-fuel aircraft
- use limited runway capacity efficiently
- respond correctly to weather degradation and emergencies

This makes the environment challenging for frontier agents because good actions are often not obvious, and naive throughput optimization can create dangerous states.

-------------------------------------------------------------------------------------

Environment Architecture

Flight Engine
- Simulates aircraft state transitions including ETA updates and fuel consumption  
- Handles approach sequencing, descent phases, and landing completion logic  

---

Runway Manager
- Manages runway availability, closures, and occupancy time windows  
- Detects and resolves allocation conflicts across multiple aircraft  

---

Weather Engine
- Integrates visibility, wind patterns, and storm conditions into the system  
- Adjusts runway usability and influences routing decisions dynamically  

---

Risk Engine
- Computes conflict probabilities and detects unsafe aircraft sequencing  
- Evaluates fuel-critical states and separation violations in real time  

---

Reward Engine
- Generates continuous reward signals based on safety and efficiency metrics  
- Encourages optimal operational decisions through performance scoring  

---

Task Engine
- Loads deterministic scenarios with controlled initial conditions  
- Supports multiple difficulty levels for training and evaluation consistency  

---

Grader Engine
- Evaluates system performance using standardized scoring logic  
- Produces reproducible scores ranging from `0.0` to `1.0`  

-------------------------------------------------------------------------------------

OpenEnv Specification

The observation exposed to the agent is a typed state snapshot of current operational conditions.

Example fields:

- current simulation time
- airport/runway status
- flight queue and approach states
- fuel remaining estimates
- weather constraints
- alerts and active risks
- aggregate operational KPIs

Illustrative observation:

```json
{
  "time": "2026-04-01T10:32:00Z",
  "airport_id": "AACE-HUB-01",
  "runways": [
    {
      "id": "RWY-27",
      "status": "available",
      "wind_limit_ok": true,
      "occupied_until": null
    },
    {
      "id": "RWY-09",
      "status": "closed_weather",
      "wind_limit_ok": false,
      "occupied_until": null
    }
  ],
  "flights": [
    {
      "id": "IND102",
      "phase": "approach",
      "eta_minutes": 5,
      "fuel_remaining_minutes": 18,
      "priority": "fuel_critical",
      "assigned_runway": null,
      "holding": false
    },
    {
      "id": "AIC204",
      "phase": "approach",
      "eta_minutes": 7,
      "fuel_remaining_minutes": 42,
      "priority": "normal",
      "assigned_runway": "RWY-27",
      "holding": false
    }
  ],
  "weather": {
    "condition": "storm_cell_near_final",
    "visibility_meters": 1200,
    "wind_speed_knots": 34,
    "crosswind_knots": 19
  },
  "alerts": [
    {
      "type": "fuel_low",
      "flight_id": "IND102",
      "severity": "high"
    }
  ],
  "metrics": {
    "conflict_probability": 0.21,
    "runway_utilization": 0.63,
    "delay_index": 0.34,
    "safety_score": 0.91
  }
}

-------------------------------------------------------------------------------------

Action Model

The action space is intentionally compact but operationally meaningful. Each action updates the environment through discrete control decisions.

Supported action families:

assign_runway(flight_id, runway_id)
sequence_landing(flight_id, sequence_position)
delay_flight(flight_id, minutes)
hold_pattern(flight_id, duration_minutes)
reroute_flight(flight_id, alternate_airport)
declare_emergency(flight_id)
clear_to_land(flight_id, runway_id)
noop()

Example conceptual action schema:

class Action(BaseModel):
    action_type: Literal[
        "assign_runway",
        "sequence_landing",
        "delay_flight",
        "hold_pattern",
        "reroute_flight",
        "declare_emergency",
        "clear_to_land",
        "noop"
    ]
    flight_id: str | None = None
    runway_id: str | None = None
    sequence_position: int | None = None
    minutes: int | None = None
    alternate_airport: str | None = None

-------------------------------------------------------------------------------------

Reward Model

Rewards are dense and multi-component so the agent gets meaningful signal over the full episode instead of only at termination, which is explicitly encouraged by the hackathon requirements.

Example conceptual reward schema:

class Reward(BaseModel):
    value: float
    safety_component: float
    efficiency_component: float
    fuel_component: float
    utilization_component: float
    penalty_component: float

-------------------------------------------------------------------------------------

State Transitions

Each step(action) performs the following:

validates the action against current environment constraints
applies the requested operational decision
advances time by one simulation interval
updates flight ETAs, fuel burn, and runway occupancy
applies weather impacts to usable capacity and safety thresholds
recomputes alerts, risks, and KPIs
returns updated observation, reward, done, and info

This keeps the environment structured, deterministic, and compatible with reproducible evaluation.

-------------------------------------------------------------------------------------

Episode Definition

Each episode is a bounded operational scenario.

Episode starts when:
- a predefined task configuration is loaded
- the runway, weather, and flight queue states are initialized
- the agent receives the first observation from reset()

Episode ends when one of the following occurs:
- all required aircraft are safely resolved
- a catastrophic failure occurs
- a task-specific deadline is exceeded
- the maximum step limit is reached

Global defaults:
- maximum steps per episode: 50
- simulation interval per step: 1 minute
- deterministic random seed per task

Failure conditions:
- runway conflict resulting in unsafe state
- unresolved fuel-critical aircraft crossing emergency threshold
- separation breach beyond permitted bounds
- repeated destructive or invalid control actions

-------------------------------------------------------------------------------------

Reward Function

AACE uses dense, shaped rewards that reflect safety-first aviation logic.

Event-level reward examples:

| Event                                       | Reward |
| ------------------------------------------- | -----: |
| Safe landing completed                      |  +1.00 |
| Correct prioritization of critical aircraft |  +0.80 |
| Conflict probability reduced materially     |  +0.60 |
| Efficient sequencing improvement            |  +0.40 |
| Delay reduced without added safety risk     |  +0.30 |
| Useful runway allocation                    |  +0.20 |
| Idle runway waste                           |  -0.10 |
| Unnecessary holding                         |  -0.20 |
| Avoidable delay increase                    |  -0.25 |
| Unsafe sequencing                           |  -1.00 |
| Fuel-critical mismanagement                 |  -2.00 |
| Severe conflict / catastrophic failure      |  -3.00 |


Aggregate reward formulation

At each step:

reward_t =
    0.45 * safety_gain
  + 0.20 * efficiency_gain
  + 0.20 * fuel_risk_reduction
  + 0.10 * runway_utilization_gain
  - 0.05 * invalid_or_wasteful_actions

Design principles:
- safety dominates all other objectives
- partial progress is rewarded continuously
- inefficient but safe behavior scores better than efficient unsafe behavior
- destructive or looping behavior is penalized
- reward values are bounded to keep training and evaluation stable

This directly supports the hackathon requirement for a meaningful reward function with partial progress signals.

-------------------------------------------------------------------------------------

Real-Time Aviation Metrics

AACE includes operational metrics that are meaningful for real aviation-style evaluation rather than artificial game scores.

Primary KPIs:

Safety Compliance Score
- Measures how well decisions preserve safe operational constraints.

Conflict Probability Score
- Estimates near-term risk of unsafe runway or approach conflict.

Fuel Risk Index
- Tracks cumulative fuel-critical exposure across flights.

Runway Utilization Efficiency
- Measures effective usage of available runway capacity over time.

Delay Index
- Captures cumulative avoidable delay relative to task conditions.

Critical Resolution Time
- Measures how quickly high-priority alerts are correctly addressed.

On-Time Resolution Ratio
- Percentage of flights resolved within target windows under scenario conditions.

These metrics are used both in reward shaping and final graders.

-------------------------------------------------------------------------------------

Task Suite

The hackathon requires at least 3 tasks with automated graders and a clear easy → medium → hard progression. AACE provides exactly that in a deterministic format.


Task 1 - Efficient Landing Scheduling

Difficulty: Easy

Objective
- Safely land inbound traffic under normal weather with moderate runway load while minimizing avoidable delays.

Initial configuration
- flights: 6 inbound
- runways: 2 available
- weather: clear
- critical flights: none
- max steps: 30

Success criteria
- all flights resolved safely
- no runway conflict
- average delay stays under threshold
- runway usage remains balanced

What it tests
- basic allocation
- queue sequencing
- non-destructive control decisions


----|


Task 2 - Weather-Constrained Operations

Difficulty: Medium

Objective
- Maintain safe and efficient throughput when weather reduces runway availability and increases operational uncertainty.

Initial configuration
- flights: 10 inbound
- runways: 2 total, 1 weather-limited
- weather: low visibility + crosswind
- critical flights: 1 moderate-priority low-fuel aircraft
- max steps: 40

Deterministic scenario values
- visibility: 1200 meters
- wind speed: 34 knots
- crosswind: 19 knots
- RWY-09 status: closed_weather
- RWY-27 status: available

Success criteria
- no critical conflict occurs
- low-fuel flight receives timely prioritization
- throughput remains acceptable
- penalties from unnecessary holding stay low

What it tests
- weather-aware planning
- constrained resource usage
- trade-off handling between delay and safety


----|


Task 3 - Emergency Conflict Resolution

Difficulty: Hard

Objective
- Resolve a high-congestion arrival wave containing a fuel-critical aircraft and elevated conflict risk under degraded capacity.

Initial configuration
- flights: 12 inbound
- runways: 2 total, 1 operational
- weather: storm-adjacent degraded approach condition
- critical flights: 1 fuel-critical, 1 unstable sequence risk
- max steps: 50

Deterministic scenario values
- critical flight: IND102
- fuel remaining: 15 minutes
- conflict evaluation radius: 5 km
- usable runway count: 1
- runway occupancy window: extended due to weather

Success criteria
- fuel-critical aircraft is resolved before emergency threshold breach
- no severe separation or runway conflict occurs
- agent avoids catastrophic prioritization mistakes
- total scenario score remains above hard-task minimum

What it tests
- long-horizon reasoning
- priority inversion avoidance
- safety-first emergency handling
- multi-objective control under pressure

-------------------------------------------------------------------------------------

Grader Design

Each task has a deterministic grader that returns a score from 0.0 to 1.0, as required by the hackathon.

Grader formula
raw_score =
    0.50 * safety_score
  + 0.25 * efficiency_score
  + 0.15 * fuel_management_score
  + 0.10 * utilization_score

final_score = min(1.0, max(0.0, raw_score))


Component interpretation

safety_score
- Penalizes conflicts, unsafe runway use, and severe operational violations

efficiency_score
- Rewards good sequencing and lower avoidable delays

fuel_management_score
- Rewards correct prioritization and timely handling of low-fuel aircraft

utilization_score
- Rewards productive runway usage without unsafe aggression


Determinism guarantees
- all tasks use fixed seeds
- all scenario parameters are explicit
- graders depend only on measurable state and action outcomes
- no subjective or non-reproducible scoring paths are used

-------------------------------------------------------------------------------------

Why This Environment Is Challenging for Frontier Models

AACE is difficult because it combines:

safety-critical constraints
long-horizon planning
competing objectives
partial operational pressure
irreversible bad decisions
task-specific prioritization logic

Simple agents that optimize only throughput or only delay will fail on harder tasks. Strong performance requires learning when to sacrifice efficiency in order to preserve safety and resolve critical risk correctly.

-------------------------------------------------------------------------------------

Baseline Inference

The project includes a root-level inference.py, as required by the hackathon. The baseline script uses an OpenAI-compatible client, reads credentials from environment variables, runs the agent across all tasks, and reports reproducible scores.

Required environment variables
- API_BASE_URL
- MODEL_NAME
- HF_TOKEN

Baseline behavior
- loads the AACE environment directly
- runs the same fixed task suite each time
- uses deterministic task seeds
- prints per-task and aggregate scores
- completes within the runtime limits described in the hackathon instructions


Important note

The README intentionally documents the inference contract and baseline behavior, while the actual implementation lives in inference.py. This keeps the repository cleaner and avoids mixing full executable logic into project documentation.

-------------------------------------------------------------------------------------

Project Structure

aace/
├── openenv.yaml
├── inference.py
├── Dockerfile
├── README.md
├── requirements.txt
├── env/
│   ├── __init__.py
│   ├── environment.py
│   ├── models.py
│   ├── reward.py
│   ├── metrics.py
│   ├── transitions.py
│   ├── tasks/
│   │   ├── task_easy.py
│   │   ├── task_medium.py
│   │   └── task_hard.py
│   └── graders/
│       ├── grader_easy.py
│       ├── grader_medium.py
│       └── grader_hard.py
└── tests/
    ├── test_env.py
    ├── test_graders.py
    └── test_openenv_contract.py


-------------------------------------------------------------------------------------

Deployment

AACE is designed to be:

- containerized with Docker
- deployable as a Hugging Face Space
- suitable for the OpenEnv validator workflow
- runnable within the hackathon resource limits of modest CPU and memory budgets

Deployment targets:

- Hugging Face Spaces with OpenEnv tagging
- Docker-based local validation
- reproducible environment startup and reset behavior

-------------------------------------------------------------------------------------

Validation Checklist

Before submission, the following must pass:

openenv validate
docker build and docker run
Hugging Face Space deploys correctly
reset() responds successfully
step() and state() behave correctly
all 3 tasks are available
all graders return values in the 0.0–1.0 range
baseline inference.py runs successfully and produces reproducible scores

-------------------------------------------------------------------------------------

Novel Contributions
1. Aviation-native agent benchmark

AACE models a high-value operational domain instead of a simplified toy task.

2. Safety-first reward shaping
The reward design prioritizes safe resolution over purely efficient throughput.

3. Real-time KPI integration
The environment tracks meaningful operational metrics rather than arbitrary scores.

4. Deterministic crisis scenarios
Hard tasks are built around reproducible emergencies and constrained control decisions.

5. Strong benchmark progression
The easy, medium, and hard tasks escalate realistically in operational complexity.

-------------------------------------------------------------------------------------

Setup
Requirements
Python 3.10+
Docker
openenv-core
Hugging Face CLI for deployment, if submitting via HF Spaces

These align with the prerequisite guidance in the hackathon document.

Local setup
git clone <your-repo-url>
cd aace
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Run locally
uv run server
Validate before submission
openenv validate

-------------------------------------------------------------------------------------

Submission Notes

AACE is designed specifically for the OpenEnv Hackathon evaluation pipeline:

practical real-world task domain
deterministic grader logic
clear difficulty progression
reproducible baseline agent execution
Docker/HF compatibility
documentation aligned to validator and reviewer expectations

-------------------------------------------------------------------------------------

Final Statement

AACE is built as a serious OpenEnv benchmark for aviation decision intelligence. It is designed not only to meet hackathon requirements, but to stand out through real-world utility, deterministic evaluation, safety-aware reward shaping, and meaningful operational metrics.





:)


<!--
====================================================
PROJECT COPYRIGHT & OWNERSHIP NOTICE
OpenEnv Hackathon Round 1 Submission - Final Commit
====================================================

This file declares ownership, originality, and rights
for this project submitted during the hackathon.

====================================================
-->

© Copyright Notice

Project Name: AACE (Automated Aviation Control Environment)
Team: RIPUN BASUMATARY, VEESHAL D. BODOSA, JEU MACHAHARY
Submission: Final Commit (Hackathon)

---

Ownership Declaration

This project, including all its components such as:

* Source code
* Design architecture
* Algorithms and logic
* UI/UX implementations
* Documentation

is fully and exclusively owned by our team.

We confirm that:

* This work is original and created by us
* No unauthorized copying or plagiarism has been involved
* Any third-party tools/libraries used are properly licensed and credited
* This project has not been copied, replicated, or derived from any restricted or proprietary source

---

Rights & Usage

* This project is submitted solely for hackathon evaluation purposes
* All intellectual property rights remain with the team
* Unauthorized use, reproduction, or distribution without permission is strictly prohibited

---

Integrity Statement

We affirm that:

> This submission represents our final and authentic work, developed with full effort, technical integrity, and adherence to hackathon guidelines.

---

Timestamp

Final Commit Date: 29/03/2026
Version: 1.0 (Final Round 1 Submission)

---

Team Acknowledgment

All team members agree to the terms stated above and confirm the authenticity of this submission.

---

<!--
====================================================
End of Copyright Notice
====================================================
-->
