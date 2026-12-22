<p align="center"><img src="docs/logo.svg" width="104" alt="GridMind logo"></p>
<h1 align="center">GridMind</h1>
<p align="center">Forecasts solar, load and price, checks meters for faults, and decides when home batteries should charge.</p>
<p align="center"><img alt="Python 3.13" src="https://img.shields.io/badge/Python%203.13-3776AB?style=flat-square&logo=python&logoColor=white"> <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"> <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white"> <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-1b64be?style=flat-square"> <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white"> <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white"> <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white"> <img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white"></p>

![GridMind homepage. The band shows average solar output for every half-hour of 2012](docs/home.jpg)

GridMind runs a group of solar homes with batteries as one power plant. Every 30 minutes it forecasts, checks each home's readings, and sends each healthy battery a setpoint. A website lets a household upload its own readings and see what a battery would have saved.

It is trained on real data from 297 homes in New South Wales. The batteries are simulated, and it is not connected to any physical equipment.

## Results

All results are from January 2012 to June 2013, which the models never saw during training or selection.

### Forecasts

Average error over the next 48 hours, as a share of the average value. Lower is better.

| Target | Live model | GridMind | Transformer | XGBoost | Same time last week |
|---|---|---|---|---|---|
| Solar output | XGBoost | **26.5%** | 28.6% | 26.5% | 47.3% |
| Load of one home | Transformer (TFT) | **46.1%** | 46.1% | 47.9% | 62.5% |
| Wholesale price | Average of both | **8.7%** | 9.7% | 8.6% | 12.2% |

The live model for each target was chosen on validation data, not on these results. Inputs use recorded weather, so real solar error will be higher. With yesterday's weather as the only forecast, the Transformer's solar error rises from 0.036 to 0.056 kWh per half-hour.

### Battery control

30 homes the learning agent never saw, each with a simulated 13.5 kWh battery on spot-price electricity plus a 12c per kWh network charge.

| Controller | Bill saving per home per year | Average 5-9 pm grid draw per home | Share of the best possible |
|---|---|---|---|
| Simple rule: store spare solar, use it 5-9 pm | $35 | 0.90 to 0.53 kW | 30% |
| Reinforcement learning (PPO) | $52 | 0.90 to 0.59 kW | 37% |
| **Optimiser with GridMind's forecasts (live)** | $43 | 0.90 to 0.43 kW | 39% |
| Optimiser that knows the future (upper limit) | $96 | 0.90 to 0.30 kW | 100% |

"Best possible" counts bill savings, evening-peak relief and battery wear together. On that measure the optimiser is slightly ahead of the PPO agent, so it runs live. The agent saves more on bills alone, by cycling the battery less and easing the evening peak less. Its first version learned to do nothing, so its action design was changed once after that test.

At these savings a battery would not pay for itself on bills alone. The homes have small, older solar systems, and the figures leave out the cost of the battery.

### Fault detection

Tested on 8,000 windows of real readings, with faults added to 37.5% of them.

| | GridMind | Isolation Forest | Z-score |
|---|---|---|---|
| Precision | 98% | 95% | 92% |
| Recall | 48% | 19% | 10% |
| F1 | 0.65 | 0.32 | 0.18 |
| False alarms | 0.7% | 0.6% | 0.5% |

It finds 79% of spikes and 75% of stuck meters, but only 7% of meter bypasses, so **do not use it to detect electricity theft**. Precision will be lower in real use, where faults are rare. On LEAD, a public set of building meters with labelled anomalies, the autoencoder method reaches an average precision of only 0.10 (Isolation Forest 0.09).

### Does the fault check save money?

A deliberately fault-heavy year: 5.3% of readings corrupted.

| | Bill saving per home per year | Saving including peak and wear |
|---|---|---|
| No faults | $46 | $55 |
| Faulty meters, check off | $45 | $54 |
| Faulty meters, check on | $43 | $51 |

Holding batteries when readings look wrong **cost** $2 per home per year: an idle battery loses more than a badly informed one. The check is still useful for finding broken equipment.

### Moving to Europe

The Australian models on German and Belgian grid data, 2018 to 2020. Average error, lower is better.

| Series | Same time last week | No retraining | Tuned on 8 weeks | Trained only on those 8 weeks |
|---|---|---|---|---|
| Germany Solar | 33.4% | 28.5% | 20.3% | 77.2% |
| Germany Load | 4.6% | 9.6% | 5.2% | 10.3% |
| Belgium Solar | 42.0% | 28.9% | 24.0% | 76.1% |
| Belgium Load | 4.6% | 8.2% | 4.9% | 8.5% |
| Germany Price | 29.5% | 24.3% | 23.0% | 24.7% |

Solar and price carry over well with a little tuning. For national load, which repeats closely every week, using last week is still better.

## The household page

![Results page after uploading readings](docs/my-home.jpg)

Upload a CSV with `timestamp`, `load_kwh` and `solar_kwh`. Using readings to improve the models is a separate choice that is off by default, and people can download or delete their data at any time.

Scrolling the homepage plays one real day. The page turns from night to sun and back as the battery fills and empties.

![Midday in the homepage replay](docs/day.jpg)

## The fleet dashboard

![Fleet dashboard for operators](docs/ops.jpg)

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[train,dev]"
.venv\Scripts\python -m gridmind.pipeline            # download, train, evaluate, release (over an hour on a laptop)
.venv\Scripts\python -m gridmind.replay              # play three real days, with faults injected, into a local database
.venv\Scripts\python -m uvicorn gridmind.api:create_app --factory --port 8460
```

Open http://localhost:8460 for the website and http://localhost:8460/ops for the fleet dashboard. Trained models are included, so you can skip the pipeline step and start the server straight away. The replay step needs the raw data, so run `python -m gridmind.download` and `python -m gridmind.data` before it.

Without keys configured, the fleet API on a development server is open to anyone who can reach it, so keep it on localhost.

### Production

```powershell
python infra/make_env.py
docker compose -f infra/docker-compose.yml up -d --build
```

Add your contact address as `GRIDMIND_CONTACT_EMAIL` in `infra/.env` before starting. It appears on the privacy page.

This starts TimescaleDB, the API and one worker. With `GRIDMIND_ENV=production` the API refuses to start on SQLite, or without two different keys of at least 24 characters. The API listens on localhost only: put a TLS proxy in front. Run one API process, because the cycle lock is per process.

Push readings to `POST /ingest`. The worker runs a cycle when a new half-hour of market data arrives, so send market data last.

### Which database

Development uses a local SQLite file, created on first run. The Docker setup includes PostgreSQL, so there is nothing to connect.

To use a hosted PostgreSQL such as Supabase or Neon, set `GRIDMIND_DATABASE_URL=postgresql+psycopg://...`. On Supabase, use the direct or session-pooler connection (port 5432), not the transaction pooler. Also turn off Supabase's Data API for this project, or enable row level security on every table. Otherwise Supabase's public API may expose household readings.

| Endpoint | Key | Returns |
|---|---|---|
| `POST /ingest` | operator | Stores homes, telemetry, prices and weather. Safe to repeat. |
| `POST /dispatch` | operator | Runs a cycle and returns setpoints for the next half-hour |
| `POST /forecast` | viewer | P10, P50 and P90 for solar, load and price |
| `POST /health` | viewer | Anomaly score and status per home |
| `GET /fleet/summary` | viewer | Stored energy, savings to date, peak reduction |
| `GET /monitoring/accuracy` | viewer | Live error against the error at release, and whether to retrain |
| `GET /livez`, `GET /readyz` | none | Health probes |
| `GET /metrics` | viewer | Prometheus metrics |

Weather sent to `/ingest` should include the forecast for the next 48 hours. Any missing hour reuses the day before.

### What happens when something breaks

| Problem | Behaviour |
|---|---|
| A home's readings look faulty, tampered with or late | Its battery holds until 6 hours of clean readings |
| A reading is physically impossible | It is flagged, and left out of savings and fleet totals |
| The optimiser fails | The rule-based controller takes over for that cycle |
| Market or weather history is missing | `/dispatch` returns 409 and issues nothing |
| A model file changed since release | The service refuses to start |
| A retrained model fails its release checks | The previous models stay live |

## How it is put together

| Module | Job |
|---|---|
| `download.py`, `data.py` | Fetch, check and align raw data. Fails if the totals differ from Ausgrid's published averages by over 1%. |
| `features.py` | Model inputs, shared by training and the live service |
| `tft.py`, `forecast.py`, `baselines.py` | M1: Temporal Fusion Transformer, seasonal naive, XGBoost |
| `anomaly.py`, `lead.py` | M2: LSTM autoencoder plus forecast residuals, and the LEAD benchmark |
| `sim.py`, `optimise.py`, `dispatch.py` | M3: battery physics, MILP, PPO, back-test |
| `gating.py`, `transfer.py` | The anomaly-gate and Europe experiments |
| `engine.py`, `api.py`, `store.py`, `worker.py` | The live service |
| `accounts.py`, `household.py` | Sign-up, consent, uploads and one home's results |
| `web/` | Website, household page and fleet dashboard |
| `champion.py` | Picks the best forecaster per target on validation data |
| `pipeline.py`, `registry.py` | Retraining, release checks, hashed model bundles |

## Differences from the original plan

| Planned | Built | Why |
|---|---|---|
| Prefect, MLflow, Great Expectations, Evidently, DVC | Small modules in this repo doing the same jobs | Five extra services for one pipeline. They can be added when several people share it. |
| PyTorch Forecasting, Pyomo | The TFT written directly in PyTorch, the MILP through SciPy's HiGHS | Fewer dependencies in the live service |
| US test with Pecan Street | Not done | Needs an academic sign-up |
| Optuna tuning | Not done | No GPU on the training machine |
| React dashboard | Plain HTML, CSS and JavaScript | No build step, and a strict content security policy |

## Known limits

- The home data is from 2010 to 2013, with small solar systems. Retrain on recent data before relying on it.
- It is only meant for solar homes in New South Wales.
- There is no password reset yet. It needs an email service.
- The Docker and PostgreSQL setup has not been run on a real server.

## Data credits

[Ausgrid](https://www.ausgrid.com.au) solar home electricity data, [AEMO](https://aemo.com.au) price and demand, [Open-Meteo](https://open-meteo.com) weather, [Open Power System Data](https://data.open-power-system-data.org/time_series/), and [LEAD](https://github.com/samy101/lead-dataset). Raw data is downloaded by the code and not included here. Check each source's licence before commercial use.
