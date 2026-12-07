# Risk-Aware Optimal Exit with Reinforcement Learning (E1 v0.5)

[한국어](README.md) | [English](README_EN.md)

서강대학교 강화학습 개인 프로젝트 · 2026

## 1. 프로젝트 개요

이미 보유한 주식의 매도 시점과 수량을 순차적으로 결정하는 강화학습 문제이다. 신규 매수나 종목 선택이 아니라 청산 정책을 학습하며, 규칙 기반 전략 대비 경제적 성과와 보상·행동·상태 설계의 영향을 검증한다.

## 2. 데이터 및 환경

Kiwoom REST API 수정주가 OHLCV, 국내 8종목. 60거래일 의사결정 구간(61개 가격 행), stride 20. 시간순 분할: Train 2005–2018 (1,310), Validation 2019–2022 (376), Test 2023–2026-11-12 (360). 시장 특징은 학습 데이터에서 추정한 평균·scale로 표준화하고 ±10 clipping한다.

종목: 기아, SK하이닉스, 현대차, 삼성전자, NAVER, 카카오, 신한지주, KB금융.

### MDP 및 체결

S1: 1/5/20일 수익률, 20일 변동성, 20일 MA 괴리율, 주식 비중, 잔여 수량 비율, 잔여 기간 비율, Drawdown (최종 9차원). S0는 시장 특징 5개를 마스킹하며 간접 가격 정보는 남는다. A1: Hold/25/50/75/100% 매도; A0: Hold/전량 매도; A2: 양의 매도 요청이 정수 절삭으로 0주가 되는 경우 최소 1주 보정.

초기 100주, 현금 0. t 종가 관측 → t+1 시가 체결 → t+1 종가 평가. 수수료 0.1%, 세금 0.2%, 슬리피지 0.1%의 예시 비용. 전량 매도 또는 horizon 종료; 잔여 주식은 종가 평가하며 강제 매도하지 않는다.

R1 = log(V_next / V_current)

R2 = R1 − λ max(0, DD_next − DD_current)

## 3. 알고리즘과 실험 설계

SB3 PPO/A2C/DQN, MlpPolicy [64,64], CPU, γ=1, learning rate=0.0003. PPO n_steps=128, batch=64, epochs=4; A2C n_steps=16; DQN buffer=10,000, learning_starts=128, batch=64, train_freq=4, target_update_interval=250. 상세 설정은 [configs](configs/) 참조. R2 λ=0.5 및 PPO λ=0.1/0.25 비교.

17개 그룹 × 5 seeds = 85 jobs, 8,704,000 transitions, 255 checkpoints. 고정 102,400 transition checkpoint가 주 분석이며 validation-selected는 보조 분석이다. 140개 동결 RL 모델과 9개 벤치마크를 360 test episodes에서 평가했다. B0 보유, B1 즉시청산, B2 손절, B3 익절, B4 복합, B5 trailing, B6 분할매도, B7 무작위 및 EM1 노출 매칭 비교.

## 4. 주요 결과

최고 fixed RL PPO_R1 CEQ 1.399% (seed SD 0.369%p), B3 1.593%. 68개 주요 비교 중 명목 유의 6개, Holm 보정 후 0개. R2 즉시청산 유인과 A1 정수 매도 No-op을 관찰했고 A2는 실행 정합성을 개선했으나 경제적 개선을 보장하지 않았다. Validation과 Test의 결과 방향이 자주 역전되었다.

CEQ 위험회피 계수 3, CVaR 5%, 동기화 moving-block bootstrap 5,000회, primary block 6 (3/9 민감도). 실제 basic 95% CI 사용(초기 STEP 8-1 문서의 percentile 표현과 차이). Seed 간 분산과 금융 표본 불확실성을 구분한다. 유의하지 않음은 동등성 증명이 아니다.

## 5. 외부 코드 출처·사용·수정·이유

아래는 제출 전 소스 ZIP의 import 및 구현을 기준으로 한 구분이다. 외부 패키지 API 활용과 원본 소스 수정은 다르다. 원본 라이브러리 수정이나 복제는 확인되지 않았으며, 자체 구현은 프로젝트의 환경·실험·평가 코드에 해당한다.

| 출처 | 사용 코드/API | 수정·자체 구현 | 이유 |
|---|---|---|---|
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO/A2C/DQN, learn/predict/save/load, Monitor, BaseCallback, Logger, DummyVecEnv | 원본 알고리즘 수정 미확인; `src/experiments/training_engine.py`, `checkpoint_tracking.py`에서 설정·Guard·Tracker 구현 | 동일 예산 비교, 학습 로그, checkpoint 및 재현성 |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Env, spaces, Wrapper, ObservationWrapper, check_env | `src/envs/`의 OptimalExitEnv, TrainingEnv, FiniteHorizon, 정규화 및 ablation wrapper | 금융 체결·회계·종료 의미 및 통제 실험 구현 |
| [PyTorch](https://github.com/pytorch/pytorch) | SB3 백엔드, RNG API | `checkpoint_tracking.py`의 RNG 저장·복원, CPU 설정; 원본 수정 미확인 | 평가가 학습 난수 흐름을 변경하지 않도록 통제 |
| [Kiwoom REST API](https://openapi.kiwoom.com/) | 인증 및 일봉 조회 | `src/data/kiwoom_daily.py`, batch 수집·검증 | 실제 데이터 수집, 주문 기능 없이 연구용 읽기 전용 |

Pandas/NumPy/PyArrow/Matplotlib/PyYAML/requests는 데이터 처리·저장·시각화·설정·HTTP에 활용한다. VectorBT, QuantStats, FinanceDataReader는 초기 후보 및 lock에 존재하지만 핵심 src/scripts에서 직접 import가 확인되지 않았다. FinRL, TensorTrade, Qlib 등은 초기 검토 후보로 최종 핵심 경로 사용이 확인되지 않았다. AI 코딩 지원을 사용했으며, 단위 테스트와 실험 감사로 검증했다.

## 6. 설치 및 실행

Windows PowerShell, Python 3.11. 아래 명령은 저장소 루트에서 실행한다. lock 파일은 원래 환경의 스냅샷이며 플랫폼별 설치 가능성은 별도 확인이 필요하다.

```powershell
git clone https://github.com/ttcoaster/risk_aware_optimal_exit.git
cd risk_aware_optimal_exit
conda create -n optimal-risk-exit python=3.11 pip -y
conda activate optimal-risk-exit
python -m pip install -r requirements-lock.txt
python -m pip check
python -m unittest discover -s tests -v
```

### 데이터 준비

Kiwoom 실계좌 API 접근 권한 필요. 키를 Git에 저장하지 않는다. 아래는 데이터 재구성 명령이며 원본 데이터의 동일성을 보장하지 않는다. 기존 동결 평가에는 원래 데이터와 scaler를 보존한다.

```powershell
$env:KIWOOM_REAL_APP_KEY = Read-Host 'Kiwoom REAL App Key'
$env:KIWOOM_REAL_APP_SECRET = Read-Host 'Kiwoom REAL App Secret'
python -m src.data.download_kiwoom_batch --symbols 000270 000660 005380 005930 035420 035720 055550 105560 --start 2005-01-01 --end 2026-11-12 --mode real
python -m src.data.validate_kiwoom_universe
python -m src.features.build_s1_features
python -m src.data.build_episode_manifest --horizon 60 --stride 20
```

저장된 `artifacts/normalization/s1_train_scaler.json`을 사용한다. 신규 학습용 scaler 재생성은 `python -m scripts.audit_observation_scaler`로 가능하나 기존 파일을 덮어쓸 수 있으므로 별도 작업 복사본에서만 실행한다.

### 학습 및 검증 예시

```powershell
python -m scripts.train_agent_smoke --algorithm all --reward both --steps 2048 --run-id smoke01
python -m scripts.prepare_experiment --profile pilot --run-id pilot61
python -m scripts.run_pilot --plan-id pilot61 --run-id pilot64
python -m scripts.evaluate_pilot --training-run pilot64 --run-id pilotval64
python -m scripts.prepare_experiment --profile full_training --run-id full61
python -m scripts.run_full_training --plan-id full61 --run-id full65
python -m scripts.evaluate_full_training --training-run full65 --run-id fullval65
```

위 명령은 신규 실행 예시이며 기존 run ID를 덮어쓰지 않는다. STEP 6-3 추적 검증, STEP 6-6~8 감사 및 STEP 7 ablation 선행 조건은 [개발 기록](docs/development/) 순서대로 수행한다.

### 동결 OOS 및 보고서

원래 모델·데이터·manifest·상위 산출물이 있어야 한다. `python -m scripts.prepare_oos --freeze-run ablationfreeze77 --run-id oos81` 이후 `python -m scripts.evaluate_oos --plan-id oos81 --run-id oos82`를 실행한다. STEP 8-3~8-7의 노출·통계·비용·하위그룹·감사를 순서대로 완료해야 아래 보고서 명령이 실행된다.

```powershell
python -m scripts.prepare_final_report --audit-run audit87 --run-id report91
python -m scripts.analyze_learning --report-id report91 --run-id learning92
python -m scripts.analyze_policy_behavior --report-id report91 --learning-id learning92 --run-id behavior93
python -m scripts.analyze_ablation_report --report-id report91 --learning-id learning92 --behavior-id behavior93 --run-id ablation94
python -m scripts.analyze_financial_report --report-id report91 --learning-id learning92 --ablation-id ablation94 --run-id financial95
```

## 7. 저장소 구조 및 제출 자료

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

최종 보고서: `reports/E1_Final_Report_v2.pptx` 및 PDF (업로드 후 제공). 
## 학습된 모델 다운로드 (Trained Models)

본 프로젝트의 최종 표본외 평가(Out-of-Sample Evaluation)에 사용된 학습 모델은 GitHub Releases를 통해 제공한다.

| 항목 | 내용 |
|---|---|
| 강화학습 알고리즘 | PPO, A2C, DQN |
| 실험 그룹 | 17개 |
| Random Seed | 5개 |
| 전체 학습 Job | 85개 |
| 최종 동결 모델 | 140개 |
| 모델 형식 | Stable-Baselines3 ZIP |

- [GitHub Release 페이지](https://github.com/ttcoaster/risk_aware_optimal_exit/releases/tag/v1.0.0)
- [학습 모델 ZIP 다운로드](https://github.com/ttcoaster/risk_aware_optimal_exit/releases/download/v1.0.0/E1_Frozen_Models_20261207_175253.zip)

### 모델 설치 방법

1. GitHub Releases에서 학습 모델 ZIP을 다운로드한다.
2. 프로젝트 루트 디렉터리에 압축을 해제한다.
3. 기존 `artifacts/` 하위 디렉터리 구조를 유지한다.
4. 프로젝트 실행 환경 및 평가 방법은 본 README의 실행 방법을 참고한다.

배포 패키지에는 최종 동결 학습 모델, 모델 경로 및 해시를 기록한 Freeze Manifest, 학습 데이터 기반 정규화 파라미터가 포함되어 있다.

## 8. 한계

8종목·45개 Test 시작일, 중첩 horizon, 수정주가 기반 회계, 예시 비용, 제한된 관측 및 표본외 일반화의 한계가 있다. 실제 투자 성과나 인과적 timing alpha를 입증하지 않는다. 최종 보고서 5종은 기존 동결 결과를 분석한 것으로 신규 학습이나 Test 재선택을 수행하지 않았다.