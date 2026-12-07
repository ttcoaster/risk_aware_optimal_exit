# Risk-Aware Optimal Exit with Reinforcement Learning (E1 v0.5)

[한국어](README.md) | [English](README_EN.md)

Sogang University · Individual reinforcement learning project · 2026

## 1. Overview

This project studies sequential liquidation of an existing equity position, rather than stock selection or new purchases. It evaluates economic performance against rule-based policies and investigates the effects of reward, action and state design.

## 2. Data and environment

Adjusted daily OHLCV from Kiwoom REST API for eight Korean equities. Each episode has 60 decisions (61 price rows), stride 20. Chronological splits: Train 2005–2018 (1,310), Validation 2019–2022 (376), Test 2023–2026-11-12 (360). Market features are standardized using train-fitted mean/scale and clipped to ±10.

Universe: Kia, SK Hynix, Hyundai Motor, Samsung Electronics, NAVER, Kakao, Shinhan Financial and KB Financial.

### MDP and execution

S1: 1/5/20-day returns, 20-day volatility, 20-day MA gap, equity weight, remaining share ratio, remaining horizon ratio and drawdown (nine dimensions). S0 masks the five market features but retains indirect price information. A1: hold or sell 25/50/75/100%; A0: hold or sell all; A2: minimum-one-share correction for positive requests rounded down to zero.

Initial position: 100 shares, zero cash. Observe close at t, execute at next open, value at next close. Illustrative commission 0.1%, tax 0.2%, slippage 0.1%. Terminate on full liquidation or horizon; residual shares are marked to market, not forcibly sold.

R1 = log(V_next / V_current)

R2 = R1 − λ max(0, DD_next − DD_current)

## 3. Algorithms and experimental design

SB3 PPO/A2C/DQN, MlpPolicy [64,64], CPU, γ=1, learning rate=0.0003. PPO n_steps=128, batch=64, epochs=4; A2C n_steps=16; DQN buffer=10,000, learning_starts=128, batch=64, train_freq=4, target_update_interval=250. See [configs](configs/) for full settings. R2 λ=0.5 with additional PPO λ=0.1/0.25 comparisons.

17 groups × 5 seeds = 85 jobs, 8,704,000 transitions and 255 checkpoints. Fixed 102,400-transition checkpoints are primary; validation-selected checkpoints are secondary. Evaluation covers 140 frozen RL models and nine benchmarks across 360 test episodes. B0 hold, B1 immediate exit, B2 stop loss, B3 take profit, B4 combined, B5 trailing, B6 scheduled sales, B7 random and EM1 exposure matching.

## 4. Main findings

Best fixed RL PPO_R1 CEQ was 1.399% (seed SD 0.369 percentage points), versus B3 at 1.593%. Of 68 primary comparisons, six were nominally significant and none survived Holm correction. R2 incentivized immediate exit; A1 exhibited integer-rounding no-ops. A2 improved execution consistency without guaranteeing economic gains. Validation and test directions frequently reversed.

CEQ risk aversion 3, CVaR 5%, synchronized moving-block bootstrap with 5,000 draws, primary block 6 (3/9 sensitivity). Actual intervals are basic 95% CIs, differing from the percentile wording in STEP 8-1. Seed dispersion and financial sampling uncertainty are distinct. Non-significance does not establish equivalence.

## 5. External code provenance: use, modifications and rationale

The following distinctions are based on imports and implementation in the supplied pre-update source snapshot. Using package APIs is distinct from editing upstream source. No upstream edits or copied implementation were identified; custom implementation refers to the project environment, experiment and evaluation code.

| Source | Used code/API | Modification/custom implementation | Rationale |
|---|---|---|---|
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO/A2C/DQN, learn/predict/save/load, Monitor, BaseCallback, Logger, DummyVecEnv | No upstream algorithm edits identified; custom configuration, Guard and Tracker in `src/experiments/training_engine.py` and `checkpoint_tracking.py` | Equal-budget comparisons, logging, checkpointing and reproducibility |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Env, spaces, Wrapper, ObservationWrapper, check_env | Custom OptimalExitEnv, TrainingEnv, FiniteHorizon, normalization and ablation wrappers in `src/envs/` | Financial execution, accounting, terminal semantics and controlled experiments |
| [PyTorch](https://github.com/pytorch/pytorch) | SB3 backend, RNG APIs | RNG preservation in `checkpoint_tracking.py`, CPU configuration; no upstream edits identified | Prevent evaluation from perturbing training RNG |
| [Kiwoom REST API](https://openapi.kiwoom.com/) | Authentication and daily chart endpoints | Custom `src/data/kiwoom_daily.py`, batch retrieval and validation | Read-only historical research data, no order placement |

Pandas/NumPy/PyArrow/Matplotlib/PyYAML/requests support data processing, storage, visualization, configuration and HTTP. VectorBT, QuantStats and FinanceDataReader appear in initial plans and the lock file, but direct imports in core src/scripts were not identified. FinRL, TensorTrade and Qlib were considered initially but not identified in the final core execution path. AI-assisted coding was used, with unit tests and experiment audits for verification.

## 6. Installation and execution

Windows PowerShell, Python 3.11. Run from repository root. The lock file is an environment snapshot; platform-specific installation compatibility requires verification.

```powershell
git clone https://github.com/ttcoaster/risk_aware_optimal_exit.git
cd risk_aware_optimal_exit
conda create -n optimal-risk-exit python=3.11 pip -y
conda activate optimal-risk-exit
python -m pip install -r requirements-lock.txt
python -m pip check
python -m unittest discover -s tests -v
```

### Data preparation

Kiwoom real API access is required. Never commit keys. These commands reconstruct data but do not guarantee identical historical bytes. Preserve original data and scaler for frozen evaluation.

```powershell
$env:KIWOOM_REAL_APP_KEY = Read-Host 'Kiwoom REAL App Key'
$env:KIWOOM_REAL_APP_SECRET = Read-Host 'Kiwoom REAL App Secret'
python -m src.data.download_kiwoom_batch --symbols 000270 000660 005380 005930 035420 035720 055550 105560 --start 2005-01-01 --end 2026-11-12 --mode real
python -m src.data.validate_kiwoom_universe
python -m src.features.build_s1_features
python -m src.data.build_episode_manifest --horizon 60 --stride 20
```

Use the stored `artifacts/normalization/s1_train_scaler.json`. For new training, `python -m scripts.audit_observation_scaler` can regenerate it; run only in a separate working copy because it may overwrite the existing scaler.

### Training and validation examples

```powershell
python -m scripts.train_agent_smoke --algorithm all --reward both --steps 2048 --run-id smoke01
python -m scripts.prepare_experiment --profile pilot --run-id pilot61
python -m scripts.run_pilot --plan-id pilot61 --run-id pilot64
python -m scripts.evaluate_pilot --training-run pilot64 --run-id pilotval64
python -m scripts.prepare_experiment --profile full_training --run-id full61
python -m scripts.run_full_training --plan-id full61 --run-id full65
python -m scripts.evaluate_full_training --training-run full65 --run-id fullval65
```

These are fresh-run examples; existing run IDs are not overwritten. Follow the [development records](docs/development/) for STEP 6-3 tracking checks, STEP 6-6–8 audits and STEP 7 ablation prerequisites.

### Frozen OOS and reporting

Original models, data, manifests and upstream artifacts are required. Run `python -m scripts.prepare_oos --freeze-run ablationfreeze77 --run-id oos81` followed by `python -m scripts.evaluate_oos --plan-id oos81 --run-id oos82`. Complete exposure, statistics, costs, subgroup and audit stages in STEP 8-3–8-7 before running the reporting commands below.

```powershell
python -m scripts.prepare_final_report --audit-run audit87 --run-id report91
python -m scripts.analyze_learning --report-id report91 --run-id learning92
python -m scripts.analyze_policy_behavior --report-id report91 --learning-id learning92 --run-id behavior93
python -m scripts.analyze_ablation_report --report-id report91 --learning-id learning92 --behavior-id behavior93 --run-id ablation94
python -m scripts.analyze_financial_report --report-id report91 --learning-id learning92 --ablation-id ablation94 --run-id financial95
```

## 7. Repository structure and deliverables

```text
configs/            # YAML
src/data/           # Data / scaler
src/features/       # S1 features
src/envs/           # Custom RL environment
src/experiments/    # Training / ablation
src/evaluation/     # Metrics / evaluation
src/policies/       # Benchmarks
src/oos/            # Frozen evaluation
src/reporting/      # Report analysis
scripts/            # CLI entry points
tests/              # Unit / regression tests
docs/development/   # Development history
reports/            # Final report (to be published)
```

Final report: `reports/E1_Final_Report_v2.pptx` and PDF (available after upload). ## Trained Model Downloads

The trained reinforcement learning models used in the final out-of-sample evaluation are available through GitHub Releases.

| Item | Description |
|---|---|
| RL algorithms | PPO, A2C, DQN |
| Experimental groups | 17 |
| Random seeds | 5 |
| Training jobs | 85 |
| Frozen RL models | 140 |
| Model format | Stable-Baselines3 ZIP |

- [GitHub Releases](https://github.com/ttcoaster/risk_aware_optimal_exit/releases/tag/v1.0.0)
- [Download Trained Models](https://github.com/ttcoaster/risk_aware_optimal_exit/releases/download/v1.0.0/E1_Frozen_Models_20261207_175253.zip)

### Model Installation

1. Download the trained model archive from GitHub Releases.
2. Extract the archive into the project root directory.
3. Preserve the original directory structure under `artifacts/`.
4. Follow the environment setup and evaluation instructions in this README.

The release package includes the frozen trained models, the freeze manifest containing model paths and hashes, and training-based normalization parameters.

## 8. Limitations

Limitations include eight equities, 45 test start dates, overlapping horizons, adjusted-price accounting, illustrative costs, limited observations and out-of-sample generalization. Results do not establish live investment performance or causal timing alpha. The five final reports analyze existing frozen results without new training or test-based reselection.