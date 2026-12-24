---
slug: regression-analysis
summary: Regression as an analyst's tool for explaining and quantifying drivers — simple and multiple linear regression, interpreting coefficients, dummy variables, log transforms and elasticities, interactions, R² and residual diagnostics, multicollinearity, confounding, and when regression does (and doesn't) support causal claims.
difficulty: intermediate
minutes: 55
prerequisites: [da-correlation]
visualizations: [linear-regression]
next: ab-testing
tags: [regression, linear regression, ols, coefficients, r squared, dummy variables, log transform, elasticity, multicollinearity, confounding, statsmodels]
practice:
  - q: "A regression of monthly sales on ad spend (thousands) and price gives: sales = 120 + 3.5·ad_spend − 8·price. Interpret the coefficients."
    solution: "Holding price constant, each extra 1,000 of ad spend is associated with 3.5 more units of sales; holding ad spend constant, each 1-unit price increase is associated with 8 fewer units. The intercept (120) is the predicted sales at zero spend and zero price — usually not meaningful on its own. These are associations unless the variation in ad spend and price was as good as random."
  - q: "In log(sales) = a + b·log(price), b = −1.4. What does b mean?"
    solution: "Price elasticity: a 1% price increase is associated with about a 1.4% decrease in sales (elastic demand). Revenue would fall when prices rise, since |b| > 1."
  - q: "Your model includes both 'tenure in months' and 'tenure in years'. What happens?"
    solution: "Perfect multicollinearity — one is an exact multiple of the other, so the coefficients can't be separately estimated (the software drops one or fails). Even strong but imperfect correlation between predictors inflates standard errors and makes coefficients unstable; check VIFs and remove/merge redundant predictors."
interview:
  - q: "How do you interpret a coefficient in multiple regression?"
    a: "It's the expected change in the outcome for a one-unit increase in that predictor, holding the other predictors in the model constant. For a dummy variable it's the difference versus the reference category. With a log outcome, 100·b is approximately the % change; with logs on both sides, b is an elasticity. Report the confidence interval, and be careful about causal language — coefficients are adjusted associations, biased by omitted confounders."
  - q: "What does R² tell you, and what doesn't it?"
    a: "R² is the share of the outcome's variance explained by the model on the data used to fit it. It doesn't tell you whether coefficients are causal or unbiased, whether the model is correctly specified, or how well it predicts new data (use out-of-sample error for that). A low R² model can still give a useful, precise estimate of one driver; a high R² can come from leakage or trends shared over time."
quiz:
  - kind: mcq
    prompt: "In y = 50 + 2x, increasing x by 3 changes the predicted y by:"
    options: ["2", "3", "6", "56"]
    answer: 2
    explanation: "Slope × change = 2 × 3."
  - kind: mcq
    prompt: "A categorical variable with 4 levels is usually included in regression as:"
    options: ["One numeric column 1–4", "3 dummy (0/1) columns with one reference level", "4 dummy columns plus an intercept", "It can't be included"]
    answer: 1
    explanation: "Including all 4 with an intercept causes perfect collinearity (the dummy trap)."
  - kind: mcq
    prompt: "A residual plot shows a curved pattern. This suggests:"
    options: ["The model is perfect", "A non-linear relationship the model misses", "Too many data points", "Multicollinearity"]
    answer: 1
    explanation: "Try transformations or polynomial terms."
  - kind: mcq
    prompt: "Ice-cream sales and drowning deaths are positively related across months. Adding temperature to the regression will most likely:"
    options: ["Increase the ice-cream coefficient", "Shrink the ice-cream coefficient toward zero", "Change nothing", "Make R² zero"]
    answer: 1
    explanation: "Temperature is the confounder driving both."
---

## [overview] Regression for analysts

**Linear regression** models an outcome as a weighted sum of predictors:

ŷ = b₀ + b₁x₁ + b₂x₂ + … + bₖxₖ

Data scientists often use regression to **predict**. Analysts use it mostly to **explain and quantify**:
- *How much does revenue rise per extra 1,000 in ad spend, holding price constant?*
- *Do premium customers spend more after accounting for tenure?*
- *What's the price elasticity of demand?*

Fitted by **ordinary least squares (OLS)**: choose coefficients that minimise the sum of squared residuals (actual − predicted).

## [why] Why it matters

Simple comparisons mix up several factors at once: stores with more staff sell more — but they're also bigger and in busier locations. Multiple regression **adjusts** for several variables simultaneously, giving each driver's association *holding the others constant*. It's also the foundation for elasticity estimates, forecasting models, marketing mix models and the analysis of experiments.

## [intuition] Drawing the best line — and holding things constant

With one predictor, regression draws the line through a scatter plot that minimises squared vertical distances. The slope says "how much y changes per unit of x".

With several predictors, imagine comparing only stores that have the **same** size and location quality, and asking how sales differ with staffing. Multiple regression does this statistically for all predictors at once.

::viz[linear-regression]

## [technical] Building and reading a regression

### Coefficients
- **Intercept b₀**: prediction when all predictors are 0 (often not meaningful).
- **Slope bⱼ**: expected change in y for +1 in xⱼ, others held constant.
- **Standard error, t, p-value, 95% CI** for each coefficient: precision of the estimate.

### Categorical predictors
Dummy (one-hot) encode with one **reference** category dropped; each coefficient is the difference vs the reference.

### Transformations
| Model | Interpretation of b |
|---|---|
| y = a + b·x | +1 in x → +b in y |
| log(y) = a + b·x | +1 in x → ≈ 100·b % change in y |
| y = a + b·log(x) | +1% in x → ≈ b/100 change in y |
| log(y) = a + b·log(x) | **elasticity**: +1% in x → b % change in y |
Use logs for skewed positive variables (revenue, prices) and multiplicative effects.

### Interactions
`x₁ × x₂` lets the effect of x₁ depend on x₂ (e.g. discount effect differs by channel).

### Model fit and diagnostics
- **R²**: share of variance explained (in-sample); **adjusted R²** penalises extra predictors.
- **Residual plots**: patterns → non-linearity; funnel shape → heteroscedasticity (use robust standard errors); outliers/leverage points → investigate.
- **Multicollinearity**: highly correlated predictors → unstable coefficients, wide CIs; check **VIF** (> 5–10 is a warning).
- **Out-of-sample error** if the goal is prediction.

### Assumptions (OLS inference)
Linearity, independent errors (beware time series and repeated customers), constant error variance, no perfect collinearity, errors roughly normal for small-sample inference.

### Causality
Coefficients are **associations adjusted for included variables**. Omitted confounders bias them; including variables that are *consequences* of the treatment (mediators) or post-treatment outcomes biases them too. For causal claims prefer experiments, or careful designs (difference-in-differences, regression discontinuity).

## [simple] A simple program to start with

Regression tells you how much one thing changes when another goes up by 1.

```python
from scipy import stats

adverts = [1, 2, 3, 4, 5]
sales = [12, 14, 17, 18, 21]

line = stats.linregress(adverts, sales)
print("One more advert adds about", round(line.slope, 1), "sales")
print("With no adverts:", round(line.intercept, 1))
print("How well the line fits:", round(line.rvalue ** 2, 2))
```

```output
One more advert adds about 2.2 sales
With no adverts: 9.8
How well the line fits: 0.98
```

**What it does:** The slope is the most useful number. The last number (R²) is close to 1, so the line fits the points well. Remember: a link does not prove that one thing causes the other.

## [example] Worked example: what drives store sales?

An analyst regresses weekly sales on staff hours, store size, a promotion flag and region. The naive single-variable slope for staff hours is large — but big stores have both more staff and more sales. Adding store size shrinks the staff coefficient to its true, smaller value: classic **confounding**. The code demonstrates this with simulated data where the true effects are known.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(3)
n = 300
size = rng.uniform(200, 1200, n)                            # m²
staff = 20 + 0.08 * size + rng.normal(0, 8, n)              # bigger stores have more staff
promo = rng.integers(0, 2, n)
region = rng.choice(["North", "South", "West"], n)
region_effect = pd.Series({"North": 0, "South": -400, "West": 300})[region].to_numpy()
# TRUE model: +25 per staff hour, +6 per m², +900 for promo weeks
sales = 2000 + 25 * staff + 6 * size + 900 * promo + region_effect + rng.normal(0, 600, n)
df = pd.DataFrame({"sales": sales, "staff": staff, "size": size, "promo": promo, "region": region})

naive = smf.ols("sales ~ staff", data=df).fit()
full = smf.ols("sales ~ staff + size + promo + C(region, Treatment('North'))", data=df).fit()
print(f"Naive staff coefficient: {naive.params['staff']:.1f}  (R² {naive.rsquared:.2f})")
print(f"Adjusted staff coefficient: {full.params['staff']:.1f}  (true value 25)")
print(full.summary().tables[1])
print(f"R² = {full.rsquared:.3f}, adj R² = {full.rsquared_adj:.3f}")

# Multicollinearity check: VIF = 1 / (1 - R² of predictor on other predictors)
r2_staff = smf.ols("staff ~ size + promo", data=df).fit().rsquared
print(f"VIF(staff) = {1 / (1 - r2_staff):.1f}")

# Log-log model: price elasticity from simulated demand with true elasticity -1.4
price = rng.uniform(5, 15, 200)
units = np.exp(6 - 1.4 * np.log(price) + rng.normal(0, 0.15, 200))
elastic = smf.ols("np.log(units) ~ np.log(price)", data=pd.DataFrame({"units": units, "price": price})).fit()
lo, hi = elastic.conf_int().loc["np.log(price)"]
print(f"\nEstimated price elasticity: {elastic.params['np.log(price)']:.2f} (95% CI {lo:.2f} to {hi:.2f})")

# Residual check: correlation of residuals with fitted values should be ~0, and no curvature
resid, fitted = full.resid, full.fittedvalues
print(f"Residual mean {resid.mean():.1f}; corr(resid, fitted²) = {np.corrcoef(resid, fitted**2)[0, 1]:.3f}")
```

The naive model attributes the effect of store size to staffing, giving a staff coefficient several times too large. Once size is in the model, the estimate drops to about 22 — its 95% confidence interval comfortably contains the true 25 — the promotion and regional effects are recovered with confidence intervals, and the VIF shows staff and size are correlated enough to widen intervals but not enough to break the model. The log-log model recovers the elasticity used in the simulation.

## [mistakes] Common mistakes

- **Causal language** for observational coefficients ("adding staff increases sales by 25 per hour").
- **Omitting key confounders** — or adding post-treatment variables.
- **Extrapolating** beyond the range of the data.
- **Ignoring residual patterns**, outliers and heteroscedasticity.
- **The dummy trap** — all categories plus an intercept.
- **Chasing R²** — adding variables until R² is high, overfitting the sample.
- **Treating repeated observations as independent** (the same customers every month) → overconfident p-values; use clustered standard errors.

## [summary] Summary

- Regression estimates each predictor's association with the outcome **holding others constant**.
- Interpret coefficients with units, dummies vs a reference, logs as % changes and elasticities.
- Check fit (R², adjusted R²), residuals, multicollinearity (VIF), and use robust/clustered SEs when needed.
- Adjusting for confounders can change conclusions dramatically — but unobserved confounders remain.
- Use regression to quantify drivers; use experiments for causal proof.
