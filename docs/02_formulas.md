# 수식 정리: Transformers Can Do Bayesian Inference

> 이 문서는 PFN(Prior-Fitted Networks) 논문의 모든 핵심 수식과 그 의미를 정리합니다.
> 논문: Müller et al., "Transformers Can Do Bayesian Inference", ICLR 2022

---

## 1. 핵심 개념: Prior-Fitted Networks (PFN)

### 1.1 베이지안 추론의 기본 공식

**베이즈 정리 (Bayes' Theorem):**

$$
p(\theta | D) = \frac{p(D | \theta) \cdot p(\theta)}{p(D)}
$$

여기서:
- `p(theta | D)`: 사후분포 (posterior) — 데이터를 본 후 파라미터에 대한 믿음
- `p(D | theta)`: 우도 (likelihood) — 파라미터가 주어졌을 때 데이터의 확률
- `p(theta)`: 사전분포 (prior) — 데이터를 보기 전 파라미터에 대한 믿음
- `p(D)`: 증거 (evidence) — 정규화 상수

### 1.2 사후 예측 분포 (Posterior Predictive Distribution, PPD)

**PFN이 근사하고자 하는 핵심 대상:**

$$
p(y_* | x_*, D_{train}) = \int p(y_* | x_*, \theta) \cdot p(\theta | D_{train}) \, d\theta
$$

여기서:
- `D_train = {(x_i, y_i)}_{i=1}^{n}`: 학습 데이터셋
- `(x_*, y_*)`: 새로운 테스트 포인트
- `theta`: 모델 파라미터

**의미:** 학습 데이터가 주어졌을 때 새 입력 `x_*`에 대한 `y_*`의 예측 분포를 구하는 것.
기존에는 MCMC/SVI로 `p(theta | D_train)`을 먼저 구한 뒤 적분했으나, PFN은 이 전체 과정을 **한 번의 forward pass**로 근사합니다.

### 1.3 PFN의 학습 목표

**PFN 학습 목표 (Equation 1 in paper):**

$$
\mathcal{L}_{PFN} = \mathbb{E}_{D \sim p(D)} \left[ \sum_{i=1}^{n} -\log q_\phi(y_i | x_i, D_{<i}) \right]
$$

여기서:
- `q_phi(y_i | x_i, D_{<i})`: PFN (파라미터 phi)이 예측하는 분포
- `D ~ p(D)`: prior에서 샘플링한 데이터셋
- `D_{<i} = {(x_j, y_j)}_{j<i}`: i번째 포인트 이전의 관측 데이터

**의미:** prior에서 데이터셋을 반복 생성하고, 각 데이터셋에서 Transformer가 이전 관측을 바탕으로 다음 관측을 얼마나 잘 예측하는지를 최적화합니다.

### 1.4 Permutation Invariant 설정에서의 학습 목표

**D_q 마스크를 사용한 학습 (실제 구현):**

$$
\mathcal{L}_{PI} = \mathbb{E}_{D \sim p(D)} \mathbb{E}_{s \sim p(s)} \left[ \sum_{i=s+1}^{n} -\log q_\phi(y_i | x_i, D_{\leq s}) \right]
$$

여기서:
- `s`: eval position (train/test 분리 위치), 랜덤 샘플링
- `D_{<=s}`: 처음 s개의 관측 (train set)
- `y_{s+1}, ..., y_n`: 예측 대상 (test set)

**Weighted 샘플링:**

$$
p(s = k) \propto \frac{1}{n - k}, \quad k = 0, 1, \ldots, n-1
$$

작은 train size에 더 높은 확률을 부여하여, 적은 데이터에서도 잘 예측하도록 학습합니다.

---

## 2. Transformer 아키텍처 수식

### 2.1 입력 인코딩

**X 인코더 (Linear):**

$$
\text{enc}_x(x_i) = W_x \cdot x_i + b_x \in \mathbb{R}^{d_{model}}
$$

**Y 인코더 (Linear):**

$$
\text{enc}_y(y_i) = W_y \cdot y_i + b_y \in \mathbb{R}^{d_{model}}
$$

**입력 합성 (train positions):**

$$
h_i^{(0)} = \text{enc}_x(x_i) + \text{enc}_y(y_i), \quad i \leq s
$$

**입력 합성 (test positions):**

$$
h_i^{(0)} = \text{enc}_x(x_i), \quad i > s
$$

여기서 `s`는 eval position (train/test 경계).

### 2.2 Positional Encoding

**Sinusoidal (standard):**

$$
PE_{(pos, 2k)} = \sin\left(\frac{pos}{10000^{2k/d_{model}}}\right)
$$

$$
PE_{(pos, 2k+1)} = \cos\left(\frac{pos}{10000^{2k/d_{model}}}\right)
$$

**Learned:**

$$
PE_{pos} = E_{pos} \in \mathbb{R}^{d_{model}}, \quad E \sim \mathcal{N}(0, d_{model}^{-0.5})
$$

**PairedScrambled (Permutation Invariant):**

$$
PE_{pos} = E_{\sigma(pos)} \in \mathbb{R}^{d_{model}}, \quad \sigma \sim \text{Uniform}(\text{Permutations})
$$

학습 가능 임베딩을 쌍으로 묶어 랜덤 셔플 → 순서 정보를 제거하여 permutation invariance 달성.

### 2.3 D_q Attention Mask

**Standard Causal Mask (autoregressive):**

$$
M_{ij}^{causal} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}
$$

**D_q Mask (PFN에서 사용):**

$$
M_{ij}^{D_q} = \begin{cases}
0 & \text{if } j \leq s \text{ (j는 train position)} \\
0 & \text{if } i = j \text{ (자기 자신)} \\
-\infty & \text{otherwise}
\end{cases}
$$

여기서 `s`는 train/test 분리 위치.

**코드 대응 (`transformer.py:34-41`):**

```python
def generate_D_q_matrix(sz, query_size):
    train_size = sz - query_size
    mask = torch.zeros(sz, sz) == 0          # 모두 True
    mask[:, train_size:].zero_()              # test 열을 모두 False
    mask |= torch.eye(sz) == 1               # 대각선은 True
    # mask를 float로 변환: True→0, False→-inf
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask
```

### 2.4 Multi-Head Self-Attention

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M^{D_q}\right) V
$$

$$
\text{MultiHead}(h) = \text{Concat}(\text{head}_1, \ldots, \text{head}_H) W^O
$$

$$
\text{head}_i = \text{Attention}(h W_i^Q, h W_i^K, h W_i^V)
$$

여기서:
- `d_k = d_model / H`: 헤드당 차원
- `H`: 헤드 수 (nhead)
- `M^{D_q}`: D_q 어텐션 마스크

### 2.5 Feed-Forward Network

$$
\text{FFN}(h) = \text{GELU}(h W_1 + b_1) W_2 + b_2
$$

**GELU 활성화 함수:**

$$
\text{GELU}(x) = x \cdot \Phi(x) \approx 0.5x \left(1 + \tanh\left[\sqrt{2/\pi}(x + 0.044715 x^3)\right]\right)
$$

### 2.6 Transformer Layer (Pre-LN)

$$
h'^{(l)} = h^{(l-1)} + \text{MultiHead}(\text{LayerNorm}(h^{(l-1)}))
$$

$$
h^{(l)} = h'^{(l)} + \text{FFN}(\text{LayerNorm}(h'^{(l)}))
$$

### 2.7 Zero Initialization (핵심 트릭)

논문의 중요한 구현 디테일: **residual connection의 출력 가중치를 0으로 초기화**

$$
W_2^{(l)} \leftarrow \mathbf{0}, \quad b_2^{(l)} \leftarrow \mathbf{0}, \quad \forall l
$$

$$
W_{out}^{attn,(l)} \leftarrow \mathbf{0}, \quad b_{out}^{attn,(l)} \leftarrow \mathbf{0}, \quad \forall l
$$

**효과:** 학습 초기에 각 레이어가 identity mapping으로 작동 → 깊은 네트워크에서도 안정적 학습.

**코드 대응 (`transformer.py:43-53`):**

```python
def init_weights(self):
    for layer in self.transformer_encoder.layers:
        nn.init.zeros_(layer.linear2.weight)      # FFN 출력
        nn.init.zeros_(layer.linear2.bias)
        nn.init.zeros_(layer.self_attn.out_proj.weight)  # Attention 출력
        nn.init.zeros_(layer.self_attn.out_proj.bias)
```

---

## 3. 손실 함수 수식

### 3.1 Gaussian Negative Log-Likelihood

**용도:** 회귀 (평균 + 분산 동시 예측)

$$
\mathcal{L}_{GaussNLL}(y, \hat{\mu}, \hat{\sigma}^2) = \frac{1}{2} \left[ \log(2\pi \hat{\sigma}^2) + \frac{(y - \hat{\mu})^2}{\hat{\sigma}^2} \right]
$$

모델 출력: `[mu_hat, sigma2_hat]` (2차원)

**코드 대응 (`train.py:78-84`):**

```python
mean_pred = output[..., 0]
var_pred = output[..., 1].abs()
losses = criterion(mean_pred.flatten(), targets.flatten(), var=var_pred.flatten())
```

### 3.2 Bar Distribution (핵심 기여)

**용도:** 회귀에서 **전체 예측 분포**를 모델링

**Step 1: 버킷 정의**

y 범위 `[y_min, y_max]`를 K개 버킷으로 분할:

$$
b_0 = y_{min}, \quad b_K = y_{max}, \quad w_k = b_{k+1} - b_k
$$

**Step 2: 버킷 확률 계산**

모델 출력 logits `z`에서 각 버킷의 확률:

$$
p_k = \frac{\exp(z_k)}{\sum_{j=0}^{K-1} \exp(z_j)} = \text{softmax}(z)_k
$$

**Step 3: 확률 밀도로 변환**

확률 밀도 = 버킷 확률 / 버킷 폭:

$$
f_k = \frac{p_k}{w_k}
$$

**Step 4: 손실 함수 (Negative Log Density)**

$$
\mathcal{L}_{Bar}(y, z) = -\log f_{k(y)} = -\log p_{k(y)} + \log w_{k(y)}
$$

여기서 `k(y)`는 y가 속하는 버킷 인덱스:

$$
k(y) = \max\{k : b_k \leq y\}
$$

**코드 대응 (`bar_distribution.py:25-33`):**

```python
def forward(self, logits, y):
    target_sample = self.map_to_bucket_idx(y)
    bucket_log_probs = torch.log_softmax(logits, -1)
    scaled_bucket_log_probs = bucket_log_probs - torch.log(self.bucket_widths)
    return -scaled_bucket_log_probs.gather(-1, target_sample.unsqueeze(-1)).squeeze(-1)
```

**평균 추정:**

$$
\hat{y} = \sum_{k=0}^{K-1} p_k \cdot \left( b_k + \frac{w_k}{2} \right)
$$

**분위수 추정:**

$$
q_\alpha = b_{k_\alpha} + w_{k_\alpha} \cdot \frac{\alpha - \sum_{j<k_\alpha} p_j}{p_{k_\alpha}}
$$

여기서 `k_alpha`는 누적 확률이 alpha를 처음 넘는 버킷.

### 3.3 Full Support Bar Distribution

**문제:** 표준 BarDistribution은 `[y_min, y_max]` 밖의 값을 처리 불가.

**해결:** 양쪽 끝 버킷에 HalfNormal 꼬리 분포를 추가.

$$
f_{left}(y) = p_0 \cdot \text{HalfNormal}_s\left(b_1 - y\right) \quad \text{for } y < b_1
$$

$$
f_{right}(y) = p_{K-1} \cdot \text{HalfNormal}_s\left(y - b_{K-1}\right) \quad \text{for } y > b_{K-1}
$$

**HalfNormal 스케일 파라미터:**

$$
s = \frac{w}{\text{HalfNormal}^{-1}(0.5)}
$$

여기서 `w`는 해당 끝 버킷의 폭. 이렇게 하면 버킷 내에 확률 질량의 50%가 들어갑니다.

**손실 함수 (끝 버킷):**

$$
\mathcal{L}_{Full}(y, z) = -\log f_{k(y)} - \log \text{HalfNormal}_s(|y - b_{edge}|) - \log w_{edge}
$$

**코드 대응 (`bar_distribution.py:89-108`):**

```python
def forward(self, logits, y):
    # ... standard bar dist calculation ...
    side_normals = (
        self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
        self.halfnormal_with_p_weight_before(self.bucket_widths[-1])
    )
    # Left tail
    log_probs[target_sample == 0] += (
        side_normals[0].log_prob((self.borders[1] - y[target_sample == 0]).clamp(min=1e-8))
        + torch.log(self.bucket_widths[0])
    )
    # Right tail
    log_probs[target_sample == self.num_bars-1] += (
        side_normals[1].log_prob(y[target_sample == self.num_bars-1] - self.borders[-2])
        + torch.log(self.bucket_widths[-1])
    )
    return -log_probs
```

### 3.4 Adaptive Bucket Limits

**고정 버킷 경계:**

$$
b_k = y_{min} + k \cdot \frac{y_{max} - y_{min}}{K}, \quad k = 0, \ldots, K
$$

**적응형 버킷 경계 (데이터 기반):**

y 샘플을 정렬한 후, 각 버킷에 동일한 수의 샘플이 들어가도록 경계를 설정:

$$
b_0 = y_{min}, \quad b_K = y_{max}
$$

$$
b_k = \frac{y^{(sorted)}_{k \cdot M} + y^{(sorted)}_{k \cdot M + 1}}{2}, \quad k = 1, \ldots, K-1
$$

여기서 `M = N / K` (버킷당 샘플 수).

**효과:** 데이터 밀도가 높은 영역에서 버킷이 촘촘해짐 → 해상도 향상.

### 3.5 Binary Cross-Entropy Loss

**용도:** 이진 분류

$$
\mathcal{L}_{BCE}(y, \hat{y}) = -\left[ y \log \sigma(\hat{y}) + (1-y) \log(1 - \sigma(\hat{y})) \right]
$$

여기서 `sigma`는 sigmoid 함수. 코드에서 `BCEWithLogitsLoss` 사용 (수치 안정성).

### 3.6 Cross-Entropy Loss

**용도:** 다중 분류

$$
\mathcal{L}_{CE}(y, z) = -\log \frac{\exp(z_y)}{\sum_{c=1}^{C} \exp(z_c)}
$$

---

## 4. Prior 수식

### 4.1 Gaussian Process Prior

**RBF (Squared Exponential) 커널:**

$$
k(x, x') = \sigma_f^2 \exp\left(-\frac{\|x - x'\|^2}{2 l^2}\right)
$$

여기서:
- `sigma_f^2`: output scale (신호 분산)
- `l`: length scale (상관 거리)

**GP 사전분포:**

$$
f(x) \sim \mathcal{GP}(m(x), k(x, x'))
$$

**관측 모델:**

$$
y = f(x) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_n^2)
$$

**GP 사후 예측 분포 (Exact Inference):**

$$
p(y_* | x_*, X, y) = \mathcal{N}(\mu_*, \sigma_*^2)
$$

$$
\mu_* = k_*^T (K + \sigma_n^2 I)^{-1} y
$$

$$
\sigma_*^2 = k_{**} - k_*^T (K + \sigma_n^2 I)^{-1} k_*
$$

여기서:
- `K_{ij} = k(x_i, x_j)`: 학습 데이터 커널 행렬
- `k_* = [k(x_*, x_1), ..., k(x_*, x_n)]^T`: 테스트-학습 커널 벡터
- `k_{**} = k(x_*, x_*)`: 테스트 자기 커널

### 4.2 Ridge Regression Prior

**모델:**

$$
y = X\beta + \varepsilon, \quad \beta \sim \mathcal{N}(0, \lambda^{-1} I), \quad \varepsilon \sim \mathcal{N}(0, \sigma^2 I)
$$

**Ridge 추정량:**

$$
\hat{\beta} = (X^T X + \lambda I)^{-1} X^T y
$$

### 4.3 Bayesian Neural Network Prior

**BNN 구조 (`priors/mlp.py`):**

$$
f(x) = W_L \cdot \text{act}(W_{L-1} \cdot \text{act}(\ldots \text{act}(W_1 \cdot x + b_1) \ldots) + b_{L-1}) + b_L
$$

**가중치 사전분포:**

$$
W_l \sim \mathcal{N}(0, \sigma_{init}^2 / (1 - p_{dropout})), \quad \text{Bernoulli dropout 적용}
$$

**은닉층 노이즈:**

$$
h_l = \text{act}(W_l h_{l-1} + b_l) + \varepsilon_l, \quad \varepsilon_l \sim \mathcal{N}(0, \sigma_{noise}^2)
$$

**하이퍼파라미터 샘플링 (meta-learning):**

| 하이퍼파라미터 | 샘플링 분포 |
|-------------|-----------|
| num_layers | 사전 정의된 분포 (e.g., Uniform(3, 8)) |
| hidden_dim | 사전 정의된 분포 |
| init_std | Gamma 분포 |
| noise_std | Gamma 분포 |
| dropout_prob | 사전 정의된 분포 |
| num_features_used | 사전 정의된 분포 |

### 4.4 Pyro Bayesian Model (Experiment 3)

**PyroModule 정의:**

$$
W_1 \sim \mathcal{N}(0, I), \quad b_1 \sim \mathcal{N}(0, I)
$$

$$
W_2 \sim \mathcal{N}(0, I), \quad b_2 \sim \mathcal{N}(0, I)
$$

$$
p(y | x) = \text{Categorical}\left(\text{softmax}(W_2 \cdot (W_1 x + b_1) + b_2)\right)
$$

---

## 5. 학습 스케줄 수식

### 5.1 Cosine Schedule with Warmup

**Warmup 단계 (step < num_warmup_steps):**

$$
\text{lr}(t) = \text{lr}_{base} \cdot \frac{t}{T_{warmup}}
$$

**Cosine Decay 단계 (step >= num_warmup_steps):**

$$
\text{lr}(t) = \text{lr}_{base} \cdot \frac{1}{2} \left( 1 + \cos\left(\pi \cdot \frac{t - T_{warmup}}{T_{total} - T_{warmup}}\right) \right)
$$

### 5.2 OpenAI Learning Rate (모델 크기 기반)

$$
\text{lr}_{OpenAI} = 0.003239 - 0.0001395 \cdot \ln(N_{params})
$$

**코드 대응 (`utils.py:54-56`):**

```python
def get_openai_lr(transformer_model):
    num_params = sum(p.numel() for p in transformer_model.parameters())
    return 0.003239 - 0.0001395 * math.log(num_params)
```

---

## 6. 평가 지표 수식

### 6.1 Negative Log-Likelihood (NLL)

$$
\text{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \log p(y_i | x_i, D_{train})
$$

### 6.2 Mean Squared Error (MSE)

$$
\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2
$$

### 6.3 AUC-ROC (Area Under ROC Curve)

$$
\text{AUC} = \int_0^1 \text{TPR}(\text{FPR}^{-1}(t)) \, dt
$$

### 6.4 Binary Cross-Entropy (평가용)

$$
\text{BCE}_{eval} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \hat{p}_i + (1-y_i) \log(1 - \hat{p}_i) \right]
$$

---

## 7. 비교 방법론 수식

### 7.1 SVI (Stochastic Variational Inference)

**ELBO 최대화:**

$$
\text{ELBO}(q) = \mathbb{E}_{q(\theta)} [\log p(D | \theta)] - \text{KL}[q(\theta) \| p(\theta)]
$$

여기서 `q(theta)`는 변분 근사 분포 (AutoDiagonalNormal 사용).

### 7.2 MCMC (NUTS)

**No-U-Turn Sampler:** Hamiltonian Monte Carlo의 자동 튜닝 변형

$$
\theta^{(t+1)} \sim p(\theta | D) \propto p(D | \theta) \cdot p(\theta)
$$

### 7.3 Expected Improvement (Acquisition Function)

**BarDistribution의 EI 계산:**

$$
\text{EI}(x) = \sum_{k=0}^{K-1} p_k \cdot \max\left( \frac{\max(b_k, f_{best}) + b_{k+1}}{2} - f_{best}, 0 \right)
$$

**코드 대응 (`bar_distribution.py:69-80`):**

```python
def ei(self, logits, best_f, maximize=True):
    bucket_means = self.borders[:-1] + self.bucket_widths / 2
    bucket_contributions = torch.tensor([
        max((bucket_max + max(bucket_min, best_f)) / 2 - best_f, 0)
        for bucket_min, bucket_max, bucket_mean in
        zip(self.borders[:-1], self.borders[1:], bucket_means)
    ])
    p = torch.softmax(logits, -1)
    return p @ bucket_contributions
```

---

## 8. Sequence Batch Normalization

**수식:**

$$
\text{SeqBN}(x) = \text{BN}(x.\text{view}(-1, d_{model})).\text{view}(*x.\text{shape})
$$

시퀀스 차원과 배치 차원을 합쳐서 BatchNorm1d를 적용한 후 원래 shape으로 복원.

---

## 9. ScaledDecoder (Temperature Scaling)

**수식:**

$$
\text{output} = \frac{\text{Linear}_1(\text{GELU}(\text{Linear}_0(h)))}{T}
$$

여기서 temperature `T`는 학습 가능:

$$
T = \text{softmax}(\text{Linear}_2(\text{GELU}(\text{Linear}_0(h)))) \cdot [1.0, 1.4, 1.7, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0]^T
$$

10개의 미리 정의된 temperature 값의 가중 합으로 표현됩니다.
