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

## 5. External Code Provenance: Use, Modifications, and Rationale

This project utilizes external open-source libraries and APIs. Using external library APIs is distinguished from directly modifying upstream source code.

Based on a review of source code imports, implementation details, and the development process, the following sections document the external code and APIs used, custom implementations and modifications, and their rationale. No direct upstream source modifications or copied implementations were identified. Custom implementation refers to the project's financial trading environment, data processing, experiment management, and evaluation modules.

### 5.1 External Libraries and APIs Used

| Source | Used Code/API | Modification/Custom Implementation | Rationale |
|---|---|---|---|
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO/A2C/DQN, learn/predict/save/load, Monitor, BaseCallback, Logger, DummyVecEnv | No upstream algorithm modifications identified; custom configuration, Guard, and Tracker in `src/experiments/training_engine.py` and `src/experiments/checkpoint_tracking.py` | Equal-training-budget comparisons, training logging, checkpoint management, and experimental reproducibility |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Env, spaces, Wrapper, ObservationWrapper, check_env | Custom OptimalExitEnv, TrainingEnv, FiniteHorizon, normalization and ablation wrappers in `src/envs/` | Financial execution, accounting, economic terminal conditions, and controlled experiments |
| [PyTorch](https://github.com/pytorch/pytorch) | SB3 computational backend and RNG APIs | RNG preservation and restoration in `src/experiments/checkpoint_tracking.py`, and CPU configuration; no upstream modifications identified | Prevent intermediate evaluation and checkpoint management from perturbing the training RNG sequence |
| [FinanceDataReader (FDR)](https://github.com/FinanceData/FinanceDataReader) | `fdr.DataReader()` for initial stock data collection, preparation, and diagnostic testing | Used the API without modifying upstream source; data collection and validation in `tests/test_fdr_data.py` and `tests/diagnose_fdr_data.py`. The final data collection pipeline was subsequently migrated to the Kiwoom REST API | Initial stock data acquisition and verification of data availability, followed by consolidation of the final data collection pipeline around the Kiwoom REST API |
| [Kiwoom REST API](https://openapi.kiwoom.com/) | Authentication and daily stock chart endpoints | Custom `src/data/kiwoom_daily.py`, `src/data/download_kiwoom_batch.py`, and data validation modules | Historical stock market data acquisition and a consistent data pipeline. Used exclusively for read-only research purposes, without order placement |

### 5.2 Additional Libraries Used

The following libraries support general data processing, storage, visualization, and execution environment configuration.

| Library | Purpose |
|---|---|
| Pandas | Financial time-series processing and aggregation of experimental results |
| NumPy | Numerical computation, financial performance metrics, and statistical analysis |
| PyArrow | Parquet-based data storage and loading |
| Matplotlib | Visualization of training progress and experimental results |
| PyYAML | Experiment configuration management |
| requests | HTTP communication with the Kiwoom REST API |

### 5.3 Frameworks Considered During Initial Planning and Installation Checks

The following libraries and frameworks were considered during the initial technology stack design but were not used in the actual project implementation, training, or evaluation.

| Library/Framework | Initial Consideration | Final Usage |
|---|---|---|
| VectorBT | Backtesting and trading simulation | Installation, import, and version checks only in `env_test.py`. Not used in the actual implementation |
| QuantStats | Financial performance metrics and performance reporting | Installation, import, and version checks only in `env_test.py`. Not used in the actual implementation |
| FinRL | Financial reinforcement learning environments and training pipelines | Initially considered. Not used in the actual implementation |
| TensorTrade | Financial trading environments and reinforcement learning systems | Initially considered. Not used in the actual implementation |
| Qlib | Financial data processing and quantitative research pipelines | Initially considered. Not used in the actual implementation |
| NautilusTrader | Trade execution and backtesting engines | Initially considered. Not used in the actual implementation |
| Lumibot | Trading strategy implementation and backtesting | Initially considered. Not used in the actual implementation |

VectorBT and QuantStats were installed and imported solely to verify the initial Python environment. Their backtesting, trading simulation, and financial performance analysis functionalities were not used in the actual project.

Instead of adopting a separate financial framework, this project implements a Gymnasium-based trading environment and custom accounting, reward, benchmark, backtesting, and performance evaluation modules. This approach enables direct control over the action space, transaction costs, reward structure, terminal conditions, and experimental settings of the optimal exit problem.

Unlike the unused frameworks listed above, FinanceDataReader was actively used for initial stock data preparation and data collection tests. The final data collection pipeline was subsequently implemented using the Kiwoom REST API.

### 5.4 Custom Implementation Scope and AI-Assisted Development

This project utilizes reinforcement learning algorithms provided by Stable-Baselines3. It does not claim to implement the original PPO, A2C, or DQN algorithms from scratch.

The main custom implementation components include:

- Gymnasium-based Risk-Aware Optimal Exit trading environment
- Accounting modules for sell-order execution, transaction costs, and portfolio valuation
- State space, action space, and reward function design
- Data collection, preprocessing, and training-data-based normalization
- Multi-seed training and checkpoint management
- Reward, Action, and State Ablation Studies
- Benchmark strategies and financial performance metric calculations
- Out-of-sample evaluation, statistical testing, and transaction cost sensitivity analysis
- Experimental integrity verification and final report generation

AI-assisted coding was used during development. Unit tests, integration tests, experiment audits, and integrity verification procedures were conducted to verify implementation correctness and the reliability of experimental results.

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
