---
slug: covariance-correlation
summary: Covariance and correlation measure whether two variables move together. They drive feature selection, multicollinearity checks, PCA and data exploration — and come with the famous warning that correlation is not causation.
difficulty: beginner
minutes: 35
prerequisites: [expectation-variance]
visualizations: [pca, linear-regression]
next: sampling
tags: [statistics, covariance, correlation, pearson, spearman, covariance matrix]
practice:
  - q: "x = (1, 2, 3, 4), y = (2, 4, 5, 9). Compute the sample covariance and the Pearson correlation."
    solution: "Means 2.5 and 5. Deviations x: (−1.5, −0.5, 0.5, 1.5), y: (−3, −1, 0, 4). Products: 4.5, 0.5, 0, 6 → sum 11. Cov = 11/3 ≈ 3.667. SD x = √(5/3) ≈ 1.291, SD y = √(26/3) ≈ 2.944. r = 3.667/(1.291·2.944) ≈ 0.965."
  - q: "Ice-cream sales and drowning deaths are strongly correlated. Does ice cream cause drowning?"
    solution: "No. A confounder, hot weather, increases both. Correlation shows association, not causation; establishing causation needs experiments (A/B tests) or causal-inference methods that control for confounders."
  - q: "y = x² for x uniformly spread over [−1, 1]. What is the Pearson correlation between x and y? Are they independent?"
    solution: "By symmetry the correlation is 0, but y is completely determined by x, so they are strongly dependent. Pearson only measures linear association."
interview:
  - q: "What's the difference between covariance and correlation?"
    a: "Covariance E[(X−μx)(Y−μy)] measures joint variation but depends on the units (scale x by 100 and the covariance scales by 100). Correlation divides by both standard deviations, giving a unitless number in [−1, 1] that's comparable across variable pairs. Correlation is covariance of the standardised variables."
  - q: "When would you use Spearman instead of Pearson correlation?"
    a: "When the relationship is monotonic but not linear, when there are outliers, or with ordinal data. Spearman is Pearson computed on ranks, so it's robust to outliers and captures any monotonic trend. Neither captures non-monotonic dependence; mutual information does."
quiz:
  - kind: mcq
    prompt: "A correlation of −0.9 means:"
    options: ["No relationship", "A strong negative linear relationship", "A weak positive relationship", "Causation"]
    answer: 1
    explanation: "As one goes up, the other tends to go down, almost linearly."
  - kind: mcq
    prompt: "Pearson correlation always lies in:"
    options: ["[0, 1]", "[−1, 1]", "(−∞, ∞)", "[0, ∞)"]
    answer: 1
    explanation: "By the Cauchy–Schwarz inequality."
  - kind: mcq
    prompt: "Zero correlation implies independence:"
    options: ["Always", "Never", "Not in general (only for jointly normal variables)", "Only for discrete variables"]
    answer: 2
    explanation: "y = x² is the classic counter-example."
  - kind: numeric
    prompt: "Cov(X, Y) = 6, SD(X) = 2, SD(Y) = 5. What is the correlation?"
    answer: 0.6
    tolerance: 0.001
    explanation: "6/(2·5)."
---

## [overview] What are covariance and correlation?

**Covariance** measures whether two variables vary together:

$$\text{Cov}(X, Y) = \mathbb{E}\big[(X - \mu_X)(Y - \mu_Y)\big]$$

- Positive: when X is above its mean, Y tends to be above its mean too.
- Negative: when one is high, the other tends to be low.
- Near zero: no **linear** tendency.

**Correlation** (Pearson's $r$) rescales covariance into a unitless number between −1 and 1:

$$\rho_{XY} = \frac{\text{Cov}(X, Y)}{\sigma_X\,\sigma_Y}$$

$r = 1$: perfect increasing line; $r = -1$: perfect decreasing line; $r = 0$: no linear relationship.

## [why] Why this matters for AI engineers

- **EDA**: correlation heatmaps are one of the first things to look at in a new dataset.
- **Feature selection**: features correlated with the target are candidates; features highly correlated with each other are redundant.
- **Multicollinearity** makes linear model coefficients unstable.
- **PCA** is an eigendecomposition of the covariance matrix.
- **Leakage detection**: a feature with a suspiciously high correlation to the target often leaks the answer.
- **Embeddings and monitoring**: correlation between model scores and business metrics; drift in feature correlations.

## [intuition] The intuition

Plot the two variables as a scatter cloud and draw lines through the means, splitting the plot into four quadrants. Points in the top-right and bottom-left quadrants contribute positive products $(x - \bar x)(y - \bar y)$; points in the other two contribute negative ones. Covariance is the average of those products. If most points sit in the "agreeing" quadrants, it's positive.

Correlation asks the same question after converting both variables to z-scores, so units don't matter: height in cm or inches gives the same correlation with weight.

::viz[pca]

A tilted, elongated cloud in the PCA simulation means strong correlation; a round cloud means little correlation.

## [technical] How it works

### Sample formulas

$$s_{xy} = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar x)(y_i - \bar y), \qquad r = \frac{s_{xy}}{s_x s_y}$$

### Properties

- $\text{Cov}(X, X) = \text{Var}(X)$.
- $\text{Cov}(aX + b, cY + d) = ac\,\text{Cov}(X, Y)$: covariance depends on scale; correlation doesn't (except for sign).
- Independent ⇒ uncorrelated. **Not** the reverse: $Y = X^2$ with symmetric $X$ has $r = 0$.
- $r^2$ is the fraction of variance in Y explained by a linear fit on X.

### Covariance matrix

For a data matrix $\mathbf{X}$ ($n\times d$, columns centred): $\boldsymbol\Sigma = \frac{1}{n-1}\mathbf{X}^\top\mathbf{X}$. Entry $(i, j)$ is $\text{Cov}(x_i, x_j)$; the diagonal holds variances. It's symmetric and positive semi-definite. The **correlation matrix** is the covariance matrix of standardised data.

### Other correlation measures

| Measure | Captures | Robust to outliers? |
|---|---|---|
| Pearson | linear relationships | no |
| Spearman | monotonic relationships (ranks) | yes |
| Kendall's τ | monotonic, based on pair ordering | yes |
| Mutual information | any dependence | — |

### Correlation is not causation

Correlations arise from **confounders** (a common cause), **reverse causation**, **selection bias** or pure chance (test enough pairs and some will correlate). A model can exploit a correlation that breaks in production when the confounder changes.

## [simple] A simple program to start with

Correlation tells you if two things go up and down together. It is between -1 and 1.

```python
import numpy as np

hours_studied = [1, 2, 3, 4, 5]
marks = [40, 50, 55, 70, 80]
hours_on_phone = [9, 7, 6, 4, 2]

print("Study and marks:", round(np.corrcoef(hours_studied, marks)[0, 1], 2))
print("Phone and marks:", round(np.corrcoef(hours_on_phone, marks)[0, 1], 2))
```

```output
Study and marks: 0.99
Phone and marks: -1.0
```

**What it does:** Close to 1 means they rise together. Close to -1 means one rises while the other falls. Close to 0 means there is no straight-line link.

## [example] Worked example

$x = (1, 2, 3, 4)$, $y = (2, 4, 5, 9)$.

1. Means: $\bar x = 2.5$, $\bar y = 5$.
2. Deviation products: $(-1.5)(-3) = 4.5$, $(-0.5)(-1) = 0.5$, $(0.5)(0) = 0$, $(1.5)(4) = 6$. Sum = 11.
3. Sample covariance $= 11/3 \approx 3.667$.
4. $s_x = \sqrt{5/3}\approx1.291$, $s_y = \sqrt{26/3}\approx2.944$.
5. $r = 3.667/(1.291\times2.944) \approx 0.965$: a strong positive linear relationship, and $r^2 \approx 0.93$ of y's variance is explained by a line in x.

## [python_full] Full program (longer)

```python
import numpy as np

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([2, 4, 5, 9], dtype=float)
cov = ((x - x.mean()) * (y - y.mean())).sum() / (len(x) - 1)
r = cov / (x.std(ddof=1) * y.std(ddof=1))
print("cov:", round(cov, 4), " np.cov:", round(np.cov(x, y)[0, 1], 4))
print("r:", round(r, 4), " np.corrcoef:", round(np.corrcoef(x, y)[0, 1], 4))

# Units change covariance but not correlation
print("cov with x in cm:", round(np.cov(x * 100, y)[0, 1], 2), " r:", round(np.corrcoef(x * 100, y)[0, 1], 4))

# Zero correlation does not mean independence
rng = np.random.default_rng(0)
u = rng.uniform(-1, 1, 10_000)
print("corr(x, x^2) =", round(np.corrcoef(u, u**2)[0, 1], 4))

# Pearson vs Spearman with an outlier
a = np.arange(20, dtype=float)
b = a + rng.normal(0, 1, 20)
b[-1] = -100            # one wild outlier
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
print("pearson:", round(np.corrcoef(a, b)[0, 1], 3), " spearman:", round(np.corrcoef(rank(a), rank(b))[0, 1], 3))

# Confounding: temperature drives both ice cream and swimming incidents
temp = rng.normal(25, 5, 1000)
ice = 3 * temp + rng.normal(0, 5, 1000)
swim = 0.5 * temp + rng.normal(0, 2, 1000)
print("corr(ice, swim) =", round(np.corrcoef(ice, swim)[0, 1], 3))
res_ice = ice - np.polyval(np.polyfit(temp, ice, 1), temp)
res_swim = swim - np.polyval(np.polyfit(temp, swim, 1), temp)
print("after removing temperature:", round(np.corrcoef(res_ice, res_swim)[0, 1], 3))

# Covariance matrix of a dataset
X = np.c_[x, y, x * 2 + 1]
print("covariance matrix:\n", np.cov(X, rowvar=False).round(3))
```

## [mistakes] Common mistakes

- **Reading correlation as causation.** Look for confounders; use experiments when decisions depend on cause.
- **Concluding "no relationship" from r ≈ 0.** The relationship may be non-linear.
- **Trusting Pearson with outliers.** One point can create or destroy a correlation; check Spearman and plot the data.
- **Comparing covariances across variables with different units.** Use correlation.

## [summary] Key takeaways

- Covariance: do two variables move together? It depends on units.
- Correlation: covariance of z-scores, in [−1, 1], measuring linear association.
- Uncorrelated ≠ independent; Spearman handles monotonic and outlier-prone data.
- The covariance matrix is central to PCA and Gaussian models; correlation never proves causation.
