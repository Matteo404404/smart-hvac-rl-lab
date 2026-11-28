# smart-hvac-rl-lab

Heating control for a simulated single-zone building. The building is a first-order RC thermal model. A Soft Actor-Critic (SAC) agent sets heater power every 15 minutes and is compared with a hysteresis thermostat and a PID controller. A PPO trainer is included but was not used for the reported results.

## Result

Cold-day evaluation, 10 episodes of 24 hours (seeds 0 to 9), from `results/logs/comparison.csv`:

| Policy | Mean comfort deviation (K) | Time in 21-23 °C band | Energy (kWh/day) | Total reward |
|---|---|---|---|---|
| Thermostat | 0.325 | 53.1% | 92.7 | -48.3 |
| PID | 0.144 | 66.1% | 92.1 | -17.8 |
| SAC | 0.185 | 67.3% | 91.1 | -18.5 |

SAC and PID end up close. SAC spends slightly more time in the band and uses about 1% less energy. PID has the lower mean deviation and a slightly better total reward. Both clearly beat the thermostat. In the single-day comparison (`results/figures/causal_day_cold_seed42.png`), SAC runs the heater at partial power, while the thermostat and PID switch between 0 and 6 kW.

The SAC policy does not transfer to warmer days. With 20 episodes per day type (`results/logs/eval_all_daytypes.csv`), it stays in the band 11% of the time on mild days, against 70% for PID. The system can only heat, so on hot days every controller fails.

`REPORT.md` has the model equations, reward design and tuning history.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Matteo404404/smart-hvac-rl-lab.git
cd smart-hvac-rl-lab
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

The package depends on PyTorch through stable-baselines3. On a CPU-only machine, `pip install torch --index-url https://download.pytorch.org/whl/cpu` first avoids the CUDA wheels. Use `.[dev]` instead of `.[test]` to also get Jupyter.

## Run

Run the scripts from the repository root.

```bash
pytest -q

# thermostat and PID only, no trained model needed
python scripts/run_baselines.py --day-type cold --n-episodes 10

# train SAC as in REPORT.md (200k steps, saves results/models/sac_hvac.zip)
python scripts/train_rl.py --algo sac --timesteps 200000 --day-type cold

# evaluation (picks up results/models/sac_hvac.zip and ppo_hvac.zip if present)
python scripts/compare_policies.py --day-type cold --n-episodes 10
python scripts/causal_day.py --day-type cold --seed 42
python scripts/eval_all_daytypes.py
python scripts/plot_pareto.py
```

Trained models are not in the repository, so the SAC rows above need the training step first. Training is stochastic, so a new run will not reproduce the table to the last digit.

## Layout

```
src/smart_hvac/
  core/         RC thermal model and Parameters dataclass
  envs/         Gymnasium HvacEnv
  control/      thermostat and PID baselines
  rl/           SAC and PPO training, model loading
  evaluation/   rollouts, metrics, plots
scripts/        command-line entry points
notebooks/      01 baselines, 02 SAC training, 03 policy analysis
results/        figures and CSV tables (models and .npz logs are ignored)
tests/
REPORT.md
```

## Limits

- The notebooks and the `01_*`, `02_*`, `03_*` figures come from an earlier version of the package. They call functions that no longer exist (`run_rollouts`, `compute_metrics`, `train_sac`, ...), so they do not run against the current code, and their numbers do not match the table above. `results/logs/sac_eval.csv` dates from the same earlier version.
- The model is a single zone with one thermal node: no solar gains, humidity or neighbouring zones. Weather is a noisy sinusoid, not measured data.
- The heater can only heat.
- One SAC training run, evaluated on cold days.

## License

MIT. See [LICENSE](LICENSE).
