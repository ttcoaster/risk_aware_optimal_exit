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

본 프로젝트는 외부 오픈소스 라이브러리 및 API를 활용하였으며, 외부 라이브러리의 API 활용과 원본 소스코드의 직접 수정은 구분한다.

소스코드의 import, 구현 내용 및 개발 과정 확인 결과를 기준으로 실제 사용한 외부 코드와 API, 자체 구현 및 수정 내용, 해당 구현의 이유를 아래와 같이 명시한다. 원본 라이브러리의 직접 수정이나 소스코드 복제는 확인되지 않았으며, 자체 구현은 프로젝트의 금융 거래 환경, 데이터 처리, 실험 관리 및 평가 코드에 해당한다.

### 5.1 실제 사용한 외부 라이브러리 및 API

| 출처 | 사용 코드/API | 수정·자체 구현 | 이유 |
|---|---|---|---|
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO/A2C/DQN, learn/predict/save/load, Monitor, BaseCallback, Logger, DummyVecEnv | 원본 알고리즘 수정 미확인; `src/experiments/training_engine.py`, `src/experiments/checkpoint_tracking.py`에서 설정·Guard·Tracker 구현 | 동일 학습 예산에서 알고리즘 비교, 학습 로그 관리, checkpoint 관리 및 실험 재현성 확보 |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Env, spaces, Wrapper, ObservationWrapper, check_env | `src/envs/`의 OptimalExitEnv, TrainingEnv, FiniteHorizon, 정규화 및 ablation wrapper 자체 구현 | 금융 거래 체결·회계 처리·경제적 종료 조건 및 통제 실험 구현 |
| [PyTorch](https://github.com/pytorch/pytorch) | SB3 연산 백엔드, RNG API | `src/experiments/checkpoint_tracking.py`의 RNG 저장·복원 및 CPU 설정; 원본 수정 미확인 | 중간 평가 및 checkpoint 관리가 학습 과정의 난수 흐름을 변경하지 않도록 통제 |
| [FinanceDataReader (FDR)](https://github.com/FinanceData/FinanceDataReader) | `fdr.DataReader()`를 이용한 초기 주식 데이터 수집·준비 및 진단 테스트 | 원본 수정 없이 API 활용; `tests/test_fdr_data.py`, `tests/diagnose_fdr_data.py`에서 데이터 수집 및 검증 수행. 최종 데이터 수집은 Kiwoom REST API 기반으로 전환 | 초기 주식 데이터 확보 및 데이터 수집 가능성 검증. 이후 최종 데이터 수집 파이프라인을 Kiwoom REST API 기반으로 일원화 |
| [Kiwoom REST API](https://openapi.kiwoom.com/) | 인증 및 일봉 조회 API | `src/data/kiwoom_daily.py`, `src/data/download_kiwoom_batch.py` 및 데이터 검증 모듈 자체 구현 | 실제 주식시장 데이터 수집 및 일관된 데이터 파이프라인 구축. 주문 기능 없이 연구용 읽기 전용으로 활용 |

### 5.2 기타 사용 라이브러리

다음 라이브러리는 프로젝트의 일반적인 데이터 처리, 저장, 시각화 및 실행 환경 구성에 활용하였다.

| 라이브러리 | 사용 목적 |
|---|---|
| Pandas | 금융 시계열 데이터 처리 및 실험 결과 집계 |
| NumPy | 수치 연산, 금융 성과지표 계산 및 통계 분석 |
| PyArrow | Parquet 기반 데이터 저장 및 로딩 |
| Matplotlib | 학습 과정 및 실험 결과 시각화 |
| PyYAML | 실험 설정 파일 관리 |
| requests | Kiwoom REST API를 이용한 HTTP 통신 |

### 5.3 초기 검토 및 설치 확인에만 사용한 프레임워크

다음 라이브러리 및 프레임워크는 초기 기술 스택 설계 과정에서 검토하였으나, 실제 프로젝트 구현·학습·평가에는 사용하지 않았다.

| 라이브러리/프레임워크 | 초기 검토 목적 | 최종 사용 여부 |
|---|---|---|
| VectorBT | 백테스트 및 거래 시뮬레이션 | `env_test.py`에서 설치·import·버전 확인만 수행. 실제 구현에 미사용 |
| QuantStats | 금융 성과지표 계산 및 성과 보고서 생성 | `env_test.py`에서 설치·import·버전 확인만 수행. 실제 구현에 미사용 |
| FinRL | 금융 강화학습 환경 및 학습 파이프라인 | 초기 검토 후보. 실제 구현에 미사용 |
| TensorTrade | 금융 거래 환경 및 강화학습 시스템 | 초기 검토 후보. 실제 구현에 미사용 |
| Qlib | 금융 데이터 처리 및 퀀트 연구 파이프라인 | 초기 검토 후보. 실제 구현에 미사용 |
| NautilusTrader | 거래 실행 및 백테스트 엔진 | 초기 검토 후보. 실제 구현에 미사용 |
| Lumibot | 거래 전략 구현 및 백테스트 | 초기 검토 후보. 실제 구현에 미사용 |

VectorBT와 QuantStats는 초기 가상환경 구성 과정에서 설치 및 정상적인 import 여부를 확인하였으나, 해당 라이브러리의 백테스트, 거래 시뮬레이션 및 금융 성과 분석 기능은 실제 프로젝트에서 사용하지 않았다.

별도의 금융 프레임워크를 사용하는 대신 Gymnasium 기반의 금융 거래 환경과 자체 회계 처리, 보상 함수, 벤치마크, 백테스트 및 성과 평가 모듈을 구현하였다. 이는 청산 문제의 행동공간, 거래비용, 보상 구조, 종료 조건 및 실험 조건을 직접 통제하기 위함이다.

FinanceDataReader는 위 미사용 프레임워크와 달리 초기 주식 데이터 준비 및 수집 테스트에 실제로 사용하였으며, 최종 데이터 수집 파이프라인은 Kiwoom REST API 기반으로 구성하였다.

### 5.4 자체 구현 범위 및 AI 코딩 지원

본 프로젝트는 Stable-Baselines3가 제공하는 강화학습 알고리즘을 활용하며, PPO, A2C 및 DQN의 원본 알고리즘을 처음부터 자체 구현한 것으로 주장하지 않는다.

프로젝트의 주요 자체 구현 범위는 다음과 같다.

- Gymnasium 기반 Risk-Aware Optimal Exit 거래 환경
- 매도 체결, 거래비용 및 포트폴리오 가치 계산을 위한 회계 모듈
- 상태공간, 행동공간 및 보상 함수 설계
- 데이터 수집, 전처리 및 학습 데이터 기반 정규화
- Multi-seed 학습 및 checkpoint 관리
- Reward, Action, State Ablation Study
- 벤치마크 전략 및 금융 성과지표 계산
- 표본외 평가, 통계 검정 및 거래비용 민감도 분석
- 실험 무결성 검증 및 최종 보고서 생성

개발 과정에서 AI 코딩 지원을 활용하였으며, 구현 코드의 정상 작동 및 실험 결과의 신뢰성을 확인하기 위해 단위 테스트, 통합 테스트, 실험 감사 및 무결성 검증을 수행하였다.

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
