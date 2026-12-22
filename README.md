# Weather Station

| Dir | What | Runs as |
|---|---|---|
| `backend/` | FastAPI API over MongoDB, serves the forecast model | systemd, uvicorn `:8000` |
| `bot/` | Telegram bot (`/now`, `/24h`, `/week`, `/forecast`) | systemd |
| `dashboard/` | Streamlit dashboard | systemd, `APP_PORT` |
| `forecast/` | Forecast model training (PyTorch) | manual |

Bot and dashboard only talk to the backend via `WEATHER_API_URL`.

## Environments

- One Poetry project per directory (`pyproject.toml` + `poetry.lock`).
- Python: `backend`, `forecast` ≥ 3.14; `bot`, `dashboard` ≥ 3.12.
- `backend` uses CPU torch (`pytorch-cpu` source) and depends on `forecast` as a non-editable path package (`weather-forecast @ ../forecast`).
- Config lives in `<dir>/.env` (copy from `.env.example`).

## Services (backend, bot, dashboard)

```shell
cd <dir>
cp .env.example .env   # fill in
./setup.sh             # poetry install into .venv, write + start systemd unit
./deinstall.sh         # stop + remove unit
```

Endpoints: `/`, `/series/`, `/series/derived`, `/weather/`, `/weather/latest`, `/weather/forecast`, `/weather/forecast/historical`, `/weather/report`, `/weather/{short}`, `POST /weather/add`.

## Forecast

```shell
git submodule update --init      # forecast/data/weather-data
cd forecast
poetry install
poetry run python weather_forecast/main.py              # train, writes models/weather-probabilistic-mlp/
poetry run python weather_forecast/plot_predictions.py  # writes plots/test_*.png
poetry run pytest tests
```

If `import torch` crashes after `poetry install` (the lock pins two `nvidia-cublas` / `nvidia-cuda-nvrtc` versions):
`poetry run pip install --no-deps --force-reinstall nvidia-cublas==13.1.1.3 nvidia-cuda-nvrtc==13.0.88`

Model: `WeatherProbabilisticMLP` (`weather_forecast/model.py`)
- input: last 24 h of temperature, pressure, humidity + hour/day-of-year sin/cos
- output: next 24 h mean + std per target (Laplace NLL, residual on last value)
- split: last 12 months = test, 28-day blocks = validation; final fit on train + validation
- full training ≈ 20 s on GPU

Test (last 12 months, same windows), MAE:

| | temperature °C | pressure hPa | humidity % | rel. MAE vs 24 h persistence |
|---|---|---|---|---|
| old TCN | 2.44 | 1.91 | 8.29 | 0.689 |
| MLP | 2.04 | 1.89 | 7.24 | 0.609 |

### Deploy a new model

```shell
cp forecast/models/weather-probabilistic-mlp/* backend/forecast-models/weather-probabilistic-mlp/
cd backend
poetry run pip install --no-deps --force-reinstall ../forecast   # poetry install skips unchanged path deps
sudo systemctl restart weather-backend
```
