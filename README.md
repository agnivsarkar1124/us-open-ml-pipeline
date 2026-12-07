# US Open Match Analytics Engine

Predicts ATP hard-court matchups from 16 seasons of results, serves them through
a FastAPI backend, and answers plain-English scouting questions with an LLM
agent whose every number is verified against the model's own API.

**[Live demo](https://agnivsarkar1124.github.io/us-open-ml-pipeline/)** ·
Python, scikit-learn, FastAPI, LangGraph, Redis, PostgreSQL

## Results

Rolling-origin backtest: for each year, train on every main-tour match before
that year's US Open, then predict the whole main draw. Hyperparameters were
fixed on the 2021–2022 US Opens before 2023–2025 was looked at.

| US Open 2023–2025 (381 held-out matches) | Accuracy | Log loss ↓ | Brier ↓ | AUC |
|---|---|---|---|---|
| **Ensemble (this model)** | **69.3%** | **0.554** | **0.189** | **0.784** |
| Elo (K = 32) | 67.7% | 0.563 | 0.194 | 0.773 |
| Elo (dynamic K) | 65.4% | 0.574 | 0.198 | 0.767 |
| v1 (gradient boosting, 3 features) | 63.5% | 0.679 | 0.236 | 0.720 |

Across all 4,781 hard-court matches in 2023–2025 the ensemble also beats Elo on
Brier (0.214 vs 0.218, 95% CI of the difference −0.007 to −0.003) and log loss
(0.614 vs 0.626).

The scouting agent, over a fixed 50-question evaluation set:

| Metric | Result |
|---|---|
| Fully verified reports | **94%** (86% first attempt; retries recovered 4) |
| Correct players identified | **100%**, including misspelled names |
| Untraceable numbers in final answers | **0.6%** (4 of 654) |
| Mean latency | 36 s per question on a laptop |

<p align="center"><img src="eval/calibration.png" width="420" alt="Calibration plot"></p>

Reproduce with `python evaluate.py`; full metrics in [`eval/results.json`](eval/results.json).

## How it works

### Leakage-free features

Every feature is Player A minus Player B, computed only from matches played
before the one being predicted.

| Feature | Description |
|---|---|
| Elo | Dynamic-K Elo, K shrinking as a player's match count grows |
| Hard-court Elo | Separate Elo over hard-court matches only |
| Serve / return | Exponentially weighted % of serve and return points won |
| Form | Elo change over 3 months; win rate over the last 10 matches |
| Ranking | Log ATP rank and ranking points |
| Context | Rest days, minutes played in the tournament, experience, age, head-to-head |

Training data is augmented with both player orders and predictions average both,
so the output never depends on which player is listed first.

An ablation showed serve and return points won carry most of the signal beyond
Elo; head-to-head and age added nothing. The v1 model, gradient boosting on only
~500 US Open matches, lost to plain Elo — richer features and the full tour
dataset are what fixed it.

### Scouting agent with a grounding check

```text
   START → agent ──(tool calls)──► tools ─┐   tools: search_players · predict_match
             ▲                            │          player_profile · head_to_head
             └────────────────────────────┘
             │ (enough evidence)
             ▼
        write_report ──► verify ──(pass)──► END
             ▲             │
             └──(fail, ≤3)─┘   feedback lists each ungrounded claim
```

The agent node is an LLM with the API tools bound; `write_report` emits a
Pydantic-validated `ScoutingReport`; `verify` is plain Python, not an LLM
grading itself. Every number must appear in a tool output or be a like-for-like
difference such as an Elo gap, the predicted winner and probability must match
`predict_match` exactly, and each claim must cite a tool that was actually
called. A report still failing after 3 attempts is returned marked
`unverified`, never silently.

`evals/` holds the 50 questions across six categories, including misspelled
names and questions asking for data the tools do not have. Enforcing the
prediction tool in code raised correct-player identification from 96% to 100%
and verified reports from 90% to 94%. Every category scored 93–100% except
"form" questions (3 of 5), the next thing to fix.

### Serving

- **Redis** response cache with order-independent keys and async pooling:
  0.19 ms cached vs 8.4 ms uncached median server time, measured locally.
- **PostgreSQL** model snapshots: warm starts load the trained model in ~0.1 s
  instead of retraining (~11 s).
- The API keeps serving if either Redis or Postgres goes down.
- 19 tests run in CI on every push against a scripted model and mocked API, so
  they need no API key.

## Architecture

```text
   GitHub Pages frontend (HTML / CSS / JS)     LangGraph scouting agent
                  │  REST                                  │  tool calls over REST
                  ▼                                        ▼
   FastAPI on Render ── features.py → model.py (LogReg + GBM ensemble)
          │                         │
          ▼                         ▼
   Redis (response cache)    PostgreSQL (trained model snapshot)
```

| File | Role |
|---|---|
| `features.py` | Chronological, leakage-free feature builder |
| `model.py` | Ensemble model, shared by training, serving and evaluation |
| `evaluate.py` | Backtest, baselines, bootstrap CIs, calibration plot |
| `main.py` | FastAPI app |
| `agent/` | LangGraph agent: tools, graph, report schema, grounding checks |
| `evals/` | 50-question agent eval set and runner |
| `cache.py` / `db.py` | Redis cache and Postgres snapshot layers |

## API

Base URL: `https://two026-us-open-ml-predictor.onrender.com`

| Endpoint | Description |
|---|---|
| `GET /players` | Active players with enough match history |
| `POST /predict` | Win probability and breakdown for a matchup |
| `GET /players/{name}/profile` | Ratings, rank, serve/return stats, recent form |
| `GET /h2h?p1=&p2=` | Head-to-head record |
| `GET /system-status` | Cache stats, database status, data freshness |

```jsonc
// POST /predict  { "pA_name": "Jannik Sinner", "pB_name": "Carlos Alcaraz" }
{
  "winner": "Jannik Sinner", "confidence": 55.0, "cached": false,
  "matchup_breakdown": {
    "pA_hard_elo": 2327.1, "pB_hard_elo": 2171.1,
    "deciding_factors": [
      "Jannik Sinner is rated higher on hard courts (2327 vs 2171)",
      "Jannik Sinner wins more service points recently (73.7% vs 69.3%)"
    ]
  }
}
```

## Run it

```bash
git clone https://github.com/agnivsarkar1124/us-open-ml-pipeline
cd us-open-ml-pipeline
pip install -r requirements.txt
uvicorn main:app --reload        # http://127.0.0.1:8000/docs

pip install -r requirements-dev.txt
python evaluate.py               # reproduce the backtest
pytest -q                        # no API key needed
```

Optional local Postgres and Redis:

```bash
docker compose up -d
export DATABASE_URL=postgresql://usopen:usopen@localhost:5432/usopen
export REDIS_URL=redis://localhost:6379/0
```

Scouting agent:

```bash
pip install -r requirements-agent.txt
export ANTHROPIC_API_KEY=...                  # or SCOUT_PROVIDER=ollama for a free local model
python -m agent "Who wins Sinner vs Alcaraz at the US Open, and why?"
python -m evals.run_eval --api-url http://127.0.0.1:8000
```

## Limitations

- Agent evaluation numbers are single runs with a local Qwen3-8B; LLM output
  varies between runs.
- Latency figures were measured on a laptop and on local Redis, not under load.
- The model covers hard-court best-of-five singles only.
- Verification checks that numbers are traceable to tool outputs, not that the
  reasoning around them is sound.

## Next

- [ ] MCP server exposing the model as tools
- [ ] 128-player bracket simulator for the official 2026 draw

MIT License
