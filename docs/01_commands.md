# 명령어 정리: Transformers Can Do Bayesian Inference

> 이 문서는 PFN(Prior-Fitted Networks) 코드베이스의 모든 실행 명령어, 인자, 사용법을 정리합니다.

---

## 1. 환경 설정

### 1.1 가상환경 생성 및 의존성 설치

```bash
# Python 3.9+ 권장
python3 -m venv .venv
source .venv/bin/activate

# 의존성 설치
pip install -r requirements.txt
```

### 1.2 requirements.txt 주요 패키지

| 패키지 | 버전 (원본) | 역할 |
|--------|------------|------|
| `torch` | 1.9.0 | 핵심 딥러닝 프레임워크 |
| `gpytorch` | 1.5.0 | Gaussian Process 구현 |
| `pyro-ppl` | 1.7.0 | 확률적 프로그래밍 (Bayesian 모델) |
| `scikit-learn` | 0.24.2 | 데이터셋, 베이스라인 분류기 |
| `xgboost` | 1.4.0 | XGBoost 베이스라인 |
| `catboost` | 0.26.1 | CatBoost 베이스라인 |
| `botorch` | 0.6.0 | Bayesian Optimization (GP Mix) |
| `openml` | 0.12.2 | OpenML 데이터셋 로딩 |
| `blitz-bayesian-pytorch` | 0.2.7 | Bayesian 레이어 |

> **참고:** 최신 버전 사용 시 `botorch`의 `MIN_INFERRED_NOISE_LEVEL` import 오류가 발생할 수 있음. `priors/fast_gp_mix.py`에서 fallback 처리 필요.

---

## 2. 학습 명령어 (train.py)

### 2.1 기본 사용법

```bash
python train.py <prior_name> [options]
```

### 2.2 지원되는 Prior 목록

| prior_name | 클래스 | 용도 |
|------------|--------|------|
| `gp` | `priors.fast_gp.DataLoader` | GP 회귀 (RBF 커널) |
| `ridge` | `priors.ridge.DataLoader` | Ridge 회귀 |
| `stroke` | `priors.stroke.DataLoader` | 필기/곡선 생성 |
| `mix_gp` | `priors.fast_gp_mix.DataLoader` | 다중 커널 GP 혼합 |

### 2.3 전체 인자 목록

#### 모델 아키텍처 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--emsize` | 512 | Transformer 임베딩 차원 (d_model) |
| `--nlayers` | 6 | Transformer Encoder 레이어 수 |
| `--nhead` | 4 | Multi-Head Attention 헤드 수 |
| `--nhid` | 2*emsize | FFN 은닉층 차원 |
| `--dropout` | 0.0 | Dropout 비율 |

#### 학습 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--epochs` | 200 | 총 학습 에포크 |
| `--batch_size` | 1000 | 배치 크기 |
| `--bptt` | 10 | 시퀀스 길이 (context window) |
| `--lr` | 0.001 | 학습률 |
| `--warmup_epochs` | 50 | Cosine 스케줄러 warmup 에포크 |
| `--steps_per_epoch` | 10 | 에포크당 스텝 수 |
| `--validation_period` | 10 | 검증 주기 (에포크) |

#### 손실 함수 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--loss_function` | `barnll` | 손실 함수 선택 |
| `--min_y` | None | Bar Distribution y 최소값 |
| `--max_y` | None | Bar Distribution y 최대값 |
| `--num_buckets` | 100 | Bar Distribution 버킷 수 |

**loss_function 옵션:**

| 값 | 손실 함수 | 출력 차원 | 설명 |
|----|----------|----------|------|
| `gaussnll` | GaussianNLLLoss | n_out * 2 | 평균 + 분산 출력 |
| `mse` | MSELoss | n_out | 평균만 출력 |
| `ce` | CrossEntropyLoss | n_classes | 다중 분류 |
| `barnll` | BarDistribution | num_buckets | 고정 범위 이산화 |
| `adaptivebarnll` | BarDistribution (adaptive) | num_buckets | 데이터 기반 버킷 경계 |
| `adaptivefullsupportbarnll` | FullSupportBarDistribution | num_buckets | 무한 지지 적응형 |

#### 인코더/디코더 인자

| 인자 | 기본값 | 옵션 | 설명 |
|------|--------|------|------|
| `--encoder` | `linear` | `linear`, `mlp`, `positional` | X 인코더 |
| `--y_encoder` | `linear` | `linear`, `mlp`, `positional` | Y 인코더 |
| `--pos_encoder` | `sinus` | `none`, `sinus`, `learned`, `paired_scrambled_learned` | 위치 인코딩 |

#### Permutation Invariance 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--permutation_invariant_max_eval_pos` | None | 설정 시 permutation invariant 모드 활성화 |
| `--permutation_invariant_sampling` | `weighted` | `weighted` 또는 `uniform` |

#### 기타

| 인자 | 설명 |
|------|------|
| `--config` | YAML 설정 파일 경로 |
| `--extra_prior_kwargs_dict KEY=VAL` | Prior에 전달할 추가 인자 (KEY=VAL 형식) |

### 2.4 실험별 구체 명령어

#### Experiment 1: GP Prior + Gaussian NLL

```bash
python train.py gp \
    --loss_function gaussnll \
    --emsize 128 \
    --nlayers 3 \
    --nhead 4 \
    --nhid 256 \
    --bptt 20 \
    --epochs 30 \
    --batch_size 128 \
    --steps_per_epoch 50 \
    --lr 0.001 \
    --warmup_epochs 7 \
    --encoder linear \
    --y_encoder linear \
    --pos_encoder none \
    --permutation_invariant_max_eval_pos 20 \
    --permutation_invariant_sampling weighted \
    --extra_prior_kwargs_dict fuse_x_y=False num_features=1
```

**설명:**
- `gp` prior: RBF 커널 GP에서 (x, y) 쌍을 샘플링
- `gaussnll`: 평균과 분산을 동시에 예측 (출력 차원 2배)
- `bptt=20`: 20개 포인트 시퀀스 (일부는 train, 나머지는 test)
- `permutation_invariant_max_eval_pos=20`: D_q 마스크 사용, eval position을 weighted 샘플링

#### Experiment 2: Ridge Prior + Bar Distribution

```bash
python train.py ridge \
    --loss_function barnll \
    --min_y -10 \
    --max_y 10 \
    --num_buckets 100 \
    --emsize 128 \
    --nlayers 3 \
    --nhead 4 \
    --nhid 256 \
    --bptt 20 \
    --epochs 30 \
    --batch_size 128 \
    --steps_per_epoch 50 \
    --lr 0.001 \
    --warmup_epochs 7 \
    --encoder linear \
    --y_encoder linear \
    --pos_encoder none \
    --permutation_invariant_max_eval_pos 20 \
    --extra_prior_kwargs_dict fuse_x_y=False num_features=5
```

**설명:**
- `barnll`: y를 [-10, 10] 범위에서 100개 등간격 버킷으로 이산화
- 출력은 100차원 logits → softmax → 확률 분포

#### Experiment 5: GP + Adaptive Full-Support Bar Distribution

```bash
python train.py gp \
    --loss_function adaptivefullsupportbarnll \
    --num_buckets 100 \
    --emsize 128 \
    --nlayers 3 \
    --nhead 4 \
    --nhid 256 \
    --bptt 20 \
    --epochs 30 \
    --batch_size 128 \
    --steps_per_epoch 50 \
    --lr 0.001 \
    --warmup_epochs 7 \
    --encoder linear \
    --y_encoder linear \
    --pos_encoder none \
    --permutation_invariant_max_eval_pos 20 \
    --extra_prior_kwargs_dict fuse_x_y=False num_features=3
```

**설명:**
- `adaptivefullsupportbarnll`: 데이터에서 버킷 경계를 추정 + 양쪽 꼬리에 HalfNormal 분포
- `min_y`/`max_y`를 지정하지 않음 (자동 결정)

#### 논문 규모의 학습 (대형 모델)

```bash
# 논문의 tabular 모델 규모
python train.py gp \
    --loss_function barnll \
    --min_y -10 \
    --max_y 10 \
    --num_buckets 100 \
    --emsize 512 \
    --nlayers 6 \
    --nhead 8 \
    --nhid 1024 \
    --bptt 100 \
    --epochs 200 \
    --batch_size 1000 \
    --steps_per_epoch 100 \
    --lr 0.001 \
    --warmup_epochs 50 \
    --encoder linear \
    --y_encoder linear \
    --pos_encoder none \
    --permutation_invariant_max_eval_pos 100 \
    --extra_prior_kwargs_dict fuse_x_y=False num_features=60
```

---

## 3. Bayesian 모델 실험 (mcmc_svi_transformer_on_bayesian.py)

### 3.1 기본 사용법

```bash
python mcmc_svi_transformer_on_bayesian.py --solver <method> --task <task> --model_size <size>
```

### 3.2 인자 목록

| 인자 | 기본값 | 옵션 | 설명 |
|------|--------|------|------|
| `--solver` | `svi` | `svi`, `mcmc`, `svgd` | 추론 방법 |
| `--task` | `steps` | `steps`, `samples` | 실험 유형 |
| `--model_size` | `small` | `small`, `big`, `{feat}_{embed}_{layers}` | 모델 크기 |

### 3.3 모델 크기 사전 설정

| size | num_features | embed | nlayers | seq_len |
|------|-------------|-------|---------|---------|
| `small` | 3 | 5 | 2 | 300 |
| `big` | 8 | 64 | 2 | 300 |
| 커스텀 `3_5_2` | 3 | 5 | 2 | 300 |

### 3.4 구체 명령어

```bash
# SVI - training steps 실험 (다양한 SVI 스텝 수 비교)
python mcmc_svi_transformer_on_bayesian.py --solver svi --task steps --model_size small

# MCMC (NUTS) - training steps 실험
python mcmc_svi_transformer_on_bayesian.py --solver mcmc --task steps --model_size small

# SVI - training samples 실험 (다양한 학습 데이터 수 비교)
python mcmc_svi_transformer_on_bayesian.py --solver svi --task samples --model_size big

# 커스텀 모델 크기
python mcmc_svi_transformer_on_bayesian.py --solver svi --task steps --model_size 5_10_3
```

---

## 4. 테이블러 평가 (tabular.py)

### 4.1 기본 사용법

```bash
python tabular.py --method <method> [--did <dataset_id>] [--overwrite <bool>]
```

### 4.2 인자 목록

| 인자 | 기본값 | 옵션 | 설명 |
|------|--------|------|------|
| `--method` | `knn` | `knn`, `logistic`, `gp`, `bayes`, `catboost`, `xgb` | 평가할 방법 |
| `--did` | -1 | 데이터셋 인덱스 | 특정 데이터셋만 평가 (-1 = 전체) |
| `--overwrite` | False | True/False | 기존 결과 덮어쓰기 |

### 4.3 베이스라인 방법별 하이퍼파라미터 그리드

| 방법 | 주요 하이퍼파라미터 |
|------|-------------------|
| `logistic` | solver=[saga], penalty=[l1,l2,none], C=[1e-5..2.0], tol=[1e-2..1e-10] |
| `knn` | n_neighbors=[1..5] |
| `gp` | y_scale=[0.05..10.0], length_scale=[0.1..2.0] |
| `bayes` | embed=[5,10,30,64], lr=[1e-3,1e-4], steps=400, samples=400 |
| `catboost` | lr=[0.1,0.5,1.0], depth=[2,4,7], l2_leaf_reg=[0,0.5,1], iterations=[10,40,70] |
| `xgb` | min_child_weight=[0.5,1.0], lr=[0.02,0.2], subsample=[0.5,0.8], max_depth=[1,2] |

### 4.4 구체 명령어

```bash
# KNN 베이스라인
python tabular.py --method knn

# Logistic Regression
python tabular.py --method logistic

# XGBoost (특정 데이터셋)
python tabular.py --method xgb --did 0

# Bayesian NN 베이스라인
python tabular.py --method bayes

# CatBoost
python tabular.py --method catboost --overwrite True
```

---

## 5. 종합 실험 실행 (run_experiments.py)

### 5.1 기본 사용법

```bash
python run_experiments.py --experiments <exp_numbers>
```

### 5.2 실험 번호

| 번호 | 실험명 | 소요 시간 (approx.) |
|------|--------|-------------------|
| 1 | GP Prior Fitting (PFN vs Exact GP) | ~70s |
| 2 | Ridge Regression + Bar Distribution | ~80s |
| 3 | Bayesian NN Prior (PFN vs SVI) | ~170s |
| 4 | Pre-trained 모델 Tabular 평가 | ~10s |
| 5 | Adaptive Bar Distribution on GP | ~90s |

### 5.3 구체 명령어

```bash
# 모든 실험 실행
python run_experiments.py --experiments 1 2 3 4 5

# GP 관련 실험만
python run_experiments.py --experiments 1 5

# Bayesian NN 실험만
python run_experiments.py --experiments 3

# Pre-trained 모델 평가만 (빠름)
python run_experiments.py --experiments 4
```

---

## 6. 노트북 실행

### 6.1 Jupyter 서버 시작

```bash
source .venv/bin/activate
jupyter notebook
```

### 6.2 노트북 목록

| 노트북 | 논문 대응 | 설명 |
|--------|----------|------|
| `notebooks/SetupForGPFittingExperiments.ipynb` | Figure 3a | GP prior 학습 및 평가 |
| `notebooks/BayesianModels_And_Custom_Pyro_Modules.ipynb` | Section 4.2 | 커스텀 Pyro prior 생성 및 학습 |
| `notebooks/TabularEvalSimple.ipynb` | Table 1 | Pre-trained 모델 tabular 평가 |
| `notebooks/FewShotOmniglot.ipynb` | Section 4.3 | Few-shot Omniglot 실험 |

---

## 7. 그래프 생성

```bash
python docs/generate_figures.py
```

출력 위치: `docs/figures/` 디렉토리

---

## 8. 프로그래밍 방식 호출 (Python API)

### 8.1 train() 함수 직접 호출

```python
from train import train, Losses
import priors, encoders
from utils import get_weighted_single_eval_pos_sampler

total_loss, positional_losses, model = train(
    priordataloader_class=priors.fast_gp.DataLoader,  # Prior 선택
    criterion=Losses.gaussian,                         # 손실 함수
    encoder_generator=encoders.Linear,                 # X 인코더
    emsize=512,                                        # 임베딩 차원
    nhid=1024,                                         # FFN 은닉 차원
    nlayers=6,                                         # 레이어 수
    nhead=8,                                           # 어텐션 헤드 수
    dropout=0.0,
    epochs=200,
    steps_per_epoch=100,
    batch_size=1000,
    bptt=100,                                          # 시퀀스 길이
    lr=0.001,
    warmup_epochs=50,
    y_encoder_generator=encoders.Linear,               # Y 인코더
    pos_encoder_generator=None,                        # 위치 인코딩 (None = 없음)
    single_eval_pos_gen=get_weighted_single_eval_pos_sampler(100),
    extra_prior_kwargs_dict={
        'num_features': 10,
        'fuse_x_y': False,
        'hyperparameters': {"noise": 0.1, "outputscale": 1.0, "lengthscale": 0.5},
    },
    verbose=True,
)
```

### 8.2 학습된 모델로 예측

```python
import torch

model.eval()
# x_test: (seq_len, batch_size, num_features)
# y_test: (seq_len, batch_size)
with torch.no_grad():
    output = model(
        (x_test, y_test),          # (X, Y) 튜플 입력
        single_eval_pos=train_size  # train/test 분리 위치
    )
# output shape: (seq_len - train_size, batch_size, n_out)
```

### 8.3 체크포인트 저장/로드

```python
# 저장
torch.save((model.state_dict(), None), 'model.ckpt')

# 로드
from transformer import TransformerModel
import encoders

sd, _ = torch.load('model.ckpt', map_location='cpu', weights_only=False)
encoder = encoders.Linear(num_features_in, emsize)
y_encoder = encoders.Linear(1, emsize)
model = TransformerModel(encoder, n_out, emsize, nhead, nhid, nlayers, 0.0, y_encoder=y_encoder)
model.load_state_dict(sd)
model.eval()
```

---

## 9. 주의사항

1. **GPU 사용**: `torch.cuda.is_available()`에 따라 자동 선택. CPU에서도 동작하나 느림.
2. **메모리**: batch_size=1000, emsize=512일 때 약 2-4GB GPU 메모리 필요.
3. **botorch 호환성**: 최신 버전에서 `MIN_INFERRED_NOISE_LEVEL` import 실패 → fallback 처리 필요.
4. **fuse_x_y**: `False`로 설정하면 X, Y를 별도 인코딩 후 합산. `True`면 concat 후 단일 인코딩.
5. **single_eval_pos**: permutation invariant 모드에서 필수. 학습 시 매 스텝 랜덤 샘플링됨.
