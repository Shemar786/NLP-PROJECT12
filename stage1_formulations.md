# Stage 1 analysis: formulations

Definitions of every quantity computed in Stage 1, as implemented in `stage1_extract.py`, `stage1_select_layers.py`,
`stage1_features.py`, `stage1_probes.py` and `emotion_common.py`. Defaults are given in brackets.

## 0. Notation

| Symbol | Meaning |
|---|---|
| $i$ | example (ESConv: situation + initial seeker turns; EmoTwiCS: customer turn) |
| $\mathcal{T}_i$ | content tokens of $i$ (BOS and padding excluded), $n_i = \lvert\mathcal{T}_i\rvert$, truncated at 128 tokens |
| $\ell$ | layer, $\ell \in \{0,\dots,25\}$ (residual stream after decoder block $\ell$) |
| $x_{i,t}^{(\ell)} \in \mathbb{R}^{2304}$ | residual activation of token $t$ |
| $z_{i,t,j}^{(\ell)}$ | SAE feature $j$ activation, $j = 1,\dots,16384$ |
| $c \in \{1,\dots,K\}$ | emotion category; $Y_{ic} \in \{0,1\}$ (multi-hot for EmoTwiCS), $s_i$ the single label if there is exactly one |
| $y_i$ | intensity: ESConv initial intensity (1–5) or EmoTwiCS arousal |
| $\mathcal{D}_\text{tr}, \mathcal{D}_\text{va}, \mathcal{D}_\text{te}$ | train / validation / test rows (conversation-level splits) |

## 1. Representations (Stage 1a, `stage1_extract.py`)

**SAE (Gemma Scope JumpReLU).** With threshold $\theta_j$:

$$
z_{i,t,j} = \operatorname{ReLU}\!\left(x_{i,t} W_\text{enc} + b_\text{enc}\right)_j \cdot \mathbb{1}\!\left[(x_{i,t} W_\text{enc} + b_\text{enc})_j > \theta_j\right],
\qquad \hat{x}_{i,t} = z_{i,t} W_\text{dec} + b_\text{dec}
$$

($b_\text{dec}$ is not subtracted before encoding.)

**Pooling over content tokens:**

$$
\begin{aligned}
\text{sae\_mean}_{ij} &= \tfrac{1}{n_i}\textstyle\sum_{t\in\mathcal{T}_i} z_{i,t,j} &
\text{sae\_max}_{ij} &= \max_{t\in\mathcal{T}_i} z_{i,t,j} \\
\text{sae\_frequency}_{ij} &= \tfrac{1}{n_i}\textstyle\sum_{t\in\mathcal{T}_i} \mathbb{1}[z_{i,t,j} > 0] &
\text{sae\_last}_{ij} &= z_{i,t_\text{last},j} \\
\text{residual\_mean}_i &= \tfrac{1}{n_i}\textstyle\sum_{t\in\mathcal{T}_i} x_{i,t} &
\text{residual\_last}_i &= x_{i,t_\text{last}}
\end{aligned}
$$

**Diagnostics** (per example, then averaged over examples per layer):

$$
\text{FVU}_i = \frac{\sum_t \lVert \hat{x}_{i,t} - x_{i,t}\rVert^2}{\sum_t \lVert x_{i,t} - \bar{x}_i\rVert^2},\quad
\text{RelSE}_i = \frac{\sum_t \lVert \hat{x}_{i,t} - x_{i,t}\rVert^2}{\sum_t \lVert x_{i,t}\rVert^2},\quad
L0_i = \tfrac{1}{n_i}\textstyle\sum_t \lVert z_{i,t}\rVert_0,\quad
\lVert x\rVert_i = \tfrac{1}{n_i}\textstyle\sum_t \lVert x_{i,t}\rVert_2
$$

where $\bar{x}_i$ is the example's mean content-token residual. A hook check requires $x^{(\ell)}$ to match the
model's `hidden_states[ℓ+1]` (rtol $10^{-4}$, atol $10^{-5}$).

**Token statistics for Stage 2 steering** (training content tokens only, $N$ tokens):
$\mu_j = \frac{1}{N}\sum z_j$, $\sigma_j = \sqrt{\frac{1}{N}\sum z_j^2 - \mu_j^2}$, $\text{freq}_j = \frac{1}{N}\sum \mathbb{1}[z_j>0]$,
$\text{active\_mean}_j = \sum z_j / \sum \mathbb{1}[z_j>0]$.

## 2. Shared building blocks (`emotion_common.py`)

**Active features.** $\mathcal{A}(\mathcal{R}) = \{\, j : \frac{1}{\lvert\mathcal{R}\rvert}\sum_{i\in\mathcal{R}} \mathbb{1}[X_{ij} > 0] \ge f_\text{min} \,\}$
[$f_\text{min}=0.005$ in layer selection; $0.01$ in feature analysis].

**One-vs-rest AUROC** (Mann–Whitney, ties averaged). With $P_c = \{i: Y_{ic}=1\}$, $n_1 = \lvert P_c\rvert$, $n_0$ the rest, and $R_{ij}$ the rank of $X_{ij}$ among the rows:

$$
\text{AUROC}_{jc} = \frac{\sum_{i\in P_c} R_{ij} - n_1(n_1+1)/2}{n_1 n_0}
$$

**Pearson correlation** (column-wise): $r(a,b) = \dfrac{\sum_i (a_i-\bar a)(b_i-\bar b)}{\sqrt{\sum_i (a_i-\bar a)^2 \sum_i (b_i-\bar b)^2}}$, set to 0 when the denominator is $\le 10^{-12}$.

**Nuisance design matrix** $Z_i = [\,1,\ \text{category indicators},\ \log(1+\text{words}_i),\ \#\text{explicit-emotion-words}_i,\ (\text{topic indicators})\,]$
(single-label: $K-1$ category dummies; multilabel: all $K$).
**Residualization:** $\tilde{v} = v - Z\hat\beta$, $\hat\beta = \arg\min_\beta \lVert v_\text{fit} - Z_\text{fit}\beta\rVert^2$ (OLS on training rows only).

**Within-category demeaning** (single-label rows only):
$\dot X_{ij} = X_{ij} - \bar X_{j}^{(s_i)}$, $\dot y_i = y_i - \bar y^{(s_i)}$, where $\bar\cdot^{(c)}$ is the mean over rows with $s_i = c$.

**Correlation test.** $p = 2\,\Pr\!\left(T_\nu > \lvert r\rvert\sqrt{\nu/(1-r^2)}\right)$, $T_\nu \sim t_\nu$.

**Benjamini–Hochberg.** For $m$ finite p-values sorted $p_{(1)}\le\dots\le p_{(m)}$:
$q_{(k)} = \min\!\left(1,\ \min_{k'\ge k} \frac{m\,p_{(k')}}{k'}\right)$.

**ANOVA ranking** (probe feature order): $F_j$ from one-way ANOVA of $X_{\cdot j}$ on the label (multilabel: $\max_c F_{jc}$ over binary labels).
**Intensity ranking:** $\lvert r(\tilde X_{\cdot j}, \tilde y)\rvert$ after residualizing on $Z$ (no topic).

## 3. Layer selection (Stage 1b, `stage1_select_layers.py`)

Computed for each dataset × layer × pooling $p \in \{\text{mean}, \text{max}, \text{frequency}\}$ × split seed
(ESConv: 42–46; EmoTwiCS: 42). **Training and validation rows only.**

**Category separation** (training):

$$
\text{category\_top50\_auroc} = \frac{1}{50K}\sum_{c=1}^{K}\ \sum_{j \in \text{top}_{50}(\text{AUROC}_{\cdot c})} \text{AUROC}_{jc}
$$

Also logged: $\#\{j : \max_c \text{AUROC}_{jc} \ge 0.7\}$ and the validation AUROC of each category's training top-20 features.

**Intensity separation** (training, within-emotion):
$r^{w}_j = r(\dot X_{\cdot j}, \dot y)$ and

$$
\text{intensity\_top50\_within\_r} = \frac{1}{50}\sum_{j \in \text{top}_{50}(\lvert r^w\rvert)} \lvert r^w_j \rvert
$$

Also logged: $\#\{j : q_j < .05\}$ (BH on the $t$-test with $\nu = n - K - 2$) and the validation sign agreement
$\frac{1}{50}\sum_{j} \mathbb{1}[\operatorname{sign} r^{w,\text{tr}}_j = \operatorname{sign} r^{w,\text{va}}_j]$ over the top-50.

**Validation probes.** Rank features on training rows (ANOVA for category, adjusted correlation for intensity), keep
the top $k \in \{32, 128, 512\}$, fit the probes of §5, and keep the $k$ with the best validation Macro-F1 (category) or lowest MAE (intensity).
Averaged over seeds: `val_category_macro_f1` (± SD), `val_category_uar`, `val_intensity_ccc`, `val_intensity_pearson`.

**Seed stability.** $S_s$ = the 50 features with the largest $\max_c \text{AUROC}_{jc}$ for seed $s$:
$\overline{J} = \operatorname{mean}_{s<s'} \lvert S_s \cap S_{s'}\rvert / \lvert S_s \cup S_{s'}\rvert$.

**Activation profiles** (heatmaps): mean activation of those top-50 features over training rows with label $c$ (`profile`), or with intensity level $v$ (`intensity_profile`).

**Selection rule.**

1. Eligible layers: $\mathcal{L} = \{\ell : \overline{\text{FVU}}_\ell \le 0.5\}$ (all layers if none qualify).
2. For each criterion $m \in \{$`val_category_macro_f1`, `val_intensity_ccc`, `category_top50_auroc`, `intensity_top50_within_r`$\}$, take the best pooling per layer: $v_{m,\ell} = \max_p v_{m,\ell,p}$.
3. Standardize across eligible layers: $z_{m,\ell} = (v_{m,\ell} - \operatorname{mean}_{\mathcal{L}} v_m)/\operatorname{SD}_{\mathcal{L}}(v_m)$ (population SD).
4. $\text{score}_\ell = \frac{1}{4}\sum_m z_{m,\ell}$; $\ \ell^\star = \arg\max_{\ell\in\mathcal{L}} \text{score}_\ell$.
5. Pooling at $\ell^\star$: $p^\star = \arg\max_p \left(\text{val\_macro\_F1}_{\ell^\star,p} + \text{val\_CCC}_{\ell^\star,p}\right)$.
6. Joint layer: $\arg\max_{\ell \in \mathcal{L}_\text{ESConv}\cap\mathcal{L}_\text{EmoTwiCS}} \operatorname{mean}_d\, \text{score}_{d,\ell}$. Steering layer = ESConv $\ell^\star$.

## 4. Emotion-related features (Stage 1c, `stage1_features.py`)

At $(\ell^\star, p^\star)$, over active features $j \in \mathcal{A}(\mathcal{D}_\text{tr})$, $f_\text{min} = 0.01$.

### 4.1 Category features (per label $c$, training rows)

| Quantity | Formula |
|---|---|
| AUROC | $\text{AUROC}_{jc}$ (§2) |
| p-value | normal approximation $z = \dfrac{(\text{AUROC}-0.5)\,n_1 n_0}{\sqrt{n_1 n_0 (n_1+n_0+1)/12}}$, $p = 2\,\Phi(-\lvert z\rvert)$ (no tie correction) |
| q-value | BH over features, separately per label |
| Cohen's $d$ | $\dfrac{\bar X_{P_c} - \bar X_{\neg P_c}}{s_\text{pooled}}$, $s_\text{pooled}^2 = \dfrac{(n_1-1)s_1^2 + (n_0-1)s_0^2}{n_1+n_0-2}$ |
| Frequency | $\Pr(X_{ij} > 0 \mid i \in P_c)$ and $\Pr(X_{ij}>0 \mid i \notin P_c)$ |
| Selectivity index | $\dfrac{\mu_{jc} - \bar\mu_{j,\neg c}}{\mu_{jc} + \bar\mu_{j,\neg c}} \in [-1, 1]$, $\mu_{jc}$ = mean over single-label rows of $c$, $\bar\mu_{j,\neg c}$ = mean of $\mu_{jc'}$ over $c' \ne c$ |
| Held-out check | $\text{AUROC}^\text{va}_{jc}$ on validation rows |

**Category-selective:** $\ \text{cat}_j = \exists c:\ q_{jc} < .05 \wedge \text{AUROC}_{jc} \ge 0.6 \wedge \text{AUROC}^\text{va}_{jc} \ge 0.55$.

### 4.2 Intensity features

| Quantity | Formula | Rows |
|---|---|---|
| raw $r$ | $r(X_{\cdot j}, y)$ | train |
| adjusted $r$ | $r(\tilde X_{\cdot j}, \tilde y)$, residualized on $Z$ with topic, $\hat\beta$ fit on train | train (and validation, same $\hat\beta$) |
| adjusted $q$ | BH of $t$-test, $\nu = n - \operatorname{rank}(Z) - 1$ | train |
| within $r^w$ | $r(\dot X_{\cdot j}, \dot y)$ | single-label train |
| within $q$ | BH of $t$-test, $\nu = n - K_\text{obs} - 1$ | single-label train |
| permutation $p$ | $\dfrac{1 + \#\{b : \lvert r^{(b)}_j\rvert \ge \lvert r^w_j\rvert\}}{B + 1}$, $\dot y$ shuffled within each category, $B = 1000$ | single-label train |
| validation $r^w$ | same as within $r^w$ on validation rows (demeaned within validation) | single-label val |
| per-category $r_{jc}$ | $r(X_{\cdot j}, y)$ inside category $c$ (only if $n_c \ge 10$ and $\operatorname{Var}(y)>0$) | train |
| sign consistency | $\frac{1}{\lvert C\rvert}\sum_{c\in C} \mathbb{1}[\operatorname{sign} r_{jc} = \operatorname{sign} r^w_j]$ | train |

**Intensity-related:**
$\ \text{int}_j = q^w_j < .05 \ \wedge\ p^\text{perm}_j < .05 \ \wedge\ \operatorname{sign} r^{w,\text{tr}}_j = \operatorname{sign} r^{w,\text{va}}_j \ \wedge\ \text{consistency}_j \ge 0.6$.

### 4.3 Feature typing

With $\Delta_j = \max_c \lvert \text{AUROC}_{jc} - 0.5\rvert$:

$$
\text{type}_j =
\begin{cases}
\text{intensity} & \text{int}_j \wedge \Delta_j < 0.15 \\
\text{both} & \text{int}_j \wedge \text{cat}_j \ (\text{and } \Delta_j \ge 0.15)\\
\text{category} & \text{cat}_j \ (\text{otherwise}) \\
\text{none} & \text{otherwise}
\end{cases}
$$

An intensity-significant feature with $\Delta_j \ge 0.15$ that is not category-selective is typed `none`.

### 4.4 Steering sets (input to Stage 2), $k = 8$

* **Category $c$:** top-$k$ by $\text{AUROC}_{jc}$ among $q<.05$, AUROC $\ge .6$, val AUROC $\ge .55$, $d > 0$; filled from the unfiltered ranking (flag `category_relaxed`) if fewer than $k$ qualify.
* **Intensity ±:** top-$k$ by $\pm r^w_j$ among $\text{int}_j$ with the matching sign (fallback likewise flagged).
* **Shuffled-label control:** top-$k$ by AUROC after permuting training labels (seed 42).
* **Examples:** the 8 training rows with the highest `sae_max` activation per steering feature.

## 5. Recognition probes (Stage 1d, `stage1_probes.py`)

For every layer × representation (residual mean/last; SAE mean/max/frequency/last restricted to top-$k$ ranked features,
$k \in \{32,128,512\}$) plus a lexical TF-IDF baseline (ESConv: word 1–2-grams, ≤20k; EmoTwiCS: char 3–5-grams, ≤30k; fit on train).
Hyperparameters are chosen on validation; the test split is evaluated once.

**Category probe.** Standardize → logistic regression, `class_weight=balanced`, $C \in \{0.01, 0.1, 1\}$
(multilabel: one-vs-rest binary). $\hat C, \hat k = \arg\max \text{Macro-F1}_\text{va}$.

**Intensity probe.** Standardize → ridge, $\alpha \in \{1, 10, 100, 1000\}$; predictions $\hat y = \operatorname{clip}(\cdot, 1, 5)$.
$\hat\alpha, \hat k = \arg\min \text{MAE}_\text{va}$.

**Metrics.**

$$
\text{Macro-F1} = \frac{1}{K}\sum_c \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c},\qquad
\text{UAR} = \frac{1}{K}\sum_c \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}
$$

(EmoTwiCS also: Micro-F1, exact match $= \frac{1}{n}\sum_i \mathbb{1}[\hat Y_i = Y_i]$.)

$$
\text{CCC} = \frac{2\,\operatorname{cov}(y,\hat y)}{\operatorname{Var}(y) + \operatorname{Var}(\hat y) + (\bar y - \bar{\hat y})^2}\ \ (\text{population moments}),\qquad
\text{MAE} = \tfrac{1}{n}\textstyle\sum_i \lvert y_i - \hat y_i\rvert
$$

Pearson $r$ and Spearman $\rho$ are reported as undefined when $y$ or $\hat y$ is constant.

**Uncertainty.**

* Split seeds (ESConv 42–46): mean ± sample SD. The test sets overlap, so these are not independent replications.
* 95% CI (primary seed, selected layer and lexical baseline): percentile interval over $B = 1000$ bootstrap samples that resample whole conversations $g$ with replacement,
  $\text{CI} = [\hat\theta^*_{(2.5\%)},\ \hat\theta^*_{(97.5\%)}]$; samples with undefined statistics are dropped.

## 6. Thresholds at a glance

| Parameter | Default | Where |
|---|---|---|
| max tokens | 128 | extraction |
| FVU eligibility | ≤ 0.5 | layer selection |
| active-feature frequency | 0.005 / 0.01 | selection / features |
| top-$n$ for separation | 50 (val AUROC check: 20) | layer selection |
| probe feature counts $k$ | 32, 128, 512 | selection, probes |
| logistic $C$ | 0.01, 0.1, 1 | probes |
| ridge $\alpha$ | 1, 10, 100, 1000 | probes |
| BH level | 0.05 | features |
| min AUROC / val AUROC | 0.6 / 0.55 | features |
| permutations | 1000 | features |
| sign consistency | ≥ 0.6 | features |
| max category deviation $\Delta$ | < 0.15 | features |
| steering set size $k$ | 8 | features |
| bootstrap samples | 1000 | probes |
| split seeds (ESConv) | 42–46 | selection, probes |
