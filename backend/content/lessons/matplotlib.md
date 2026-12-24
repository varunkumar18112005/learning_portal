---
slug: matplotlib
summary: Matplotlib is Python's foundational plotting library. Learn the Figure/Axes model, the core plot types, subplots, labels and styling, and the plots every ML engineer makes — loss curves, distributions, scatter plots, confusion matrices — so you can see what your data and models are doing.
difficulty: beginner
minutes: 40
prerequisites: [numpy]
visualizations: []
next: seaborn
tags: [matplotlib, plotting, visualization, figure, axes, subplots, loss curves, histograms]
practice:
  - q: "Plot training and validation loss per epoch on the same axes with a legend, axis labels and a marker at the best validation epoch."
    solution: "fig, ax = plt.subplots()\nax.plot(epochs, train_loss, label='train')\nax.plot(epochs, val_loss, label='validation')\nbest = int(np.argmin(val_loss))\nax.scatter(epochs[best], val_loss[best], color='red', zorder=3, label=f'best (epoch {epochs[best]})')\nax.set(xlabel='epoch', ylabel='loss', title='Learning curves')\nax.legend()"
  - q: "Make a 1×2 figure: a histogram of feature values on the left and a scatter of feature vs target on the right."
    solution: "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))\nax1.hist(x, bins=30)\nax1.set_title('distribution')\nax2.scatter(x, y, s=8, alpha=0.5)\nax2.set(xlabel='feature', ylabel='target')\nfig.tight_layout()"
  - q: "Your loss drops from 10 to 0.01 and the curve looks flat after the first epochs. How do you make the later progress visible?"
    solution: "Use a log scale on the y-axis: ax.set_yscale('log'). Optionally smooth noisy per-step loss with a moving average."
interview:
  - q: "What's the difference between the pyplot state-machine interface and the object-oriented interface?"
    a: "pyplot functions (plt.plot, plt.title) act on an implicit 'current' figure and axes — quick for one-off plots. The object-oriented interface (fig, ax = plt.subplots(); ax.plot(...); ax.set_title(...)) works on explicit objects, which is clearer and safer for multiple subplots, functions that draw into a given axes, and production code. Prefer the OO style."
  - q: "Which plots would you make to diagnose a classification model?"
    a: "Learning curves (train vs validation loss/metric per epoch) for over/underfitting; a confusion matrix (normalised per true class) for which classes get confused; ROC and precision–recall curves for threshold trade-offs; a calibration (reliability) plot; histograms of predicted probabilities per class; and per-segment metric bar charts to find groups where the model fails."
quiz:
  - kind: mcq
    prompt: "fig, ax = plt.subplots(2, 3) creates:"
    options: ["2 figures", "One figure with a 2×3 grid of axes", "6 figures", "One axes with 6 lines"]
    answer: 1
    explanation: "ax is a 2×3 array of Axes."
  - kind: mcq
    prompt: "To compare the distributions of a continuous feature, the most direct plot is a:"
    options: ["Pie chart", "Histogram (or density plot)", "Line plot", "Bar chart of means"]
    answer: 1
    explanation: "Shows shape, spread, skew and outliers."
  - kind: mcq
    prompt: "ax.set_yscale('log') is useful when:"
    options: ["Values span several orders of magnitude", "Values are categorical", "There are negative values only", "You want a pie chart"]
    answer: 0
    explanation: "Loss curves are a classic case."
  - kind: mcq
    prompt: "Which call saves a figure to a file?"
    options: ["plt.show('file.png')", "fig.savefig('file.png', dpi=150)", "ax.export('file.png')", "plt.write('file.png')"]
    answer: 1
    explanation: "Use bbox_inches='tight' to trim whitespace."
---

## [overview] What is Matplotlib?

**Matplotlib** is the foundational Python plotting library; pandas plotting and seaborn are built on top of it. Its object model:

- A **Figure** is the whole canvas (a window or image file).
- An **Axes** is one plot inside it, with its own x/y axes, title, labels and legend. A figure can hold many axes (subplots).

```pysnippet
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([1, 2, 3, 4], [0.9, 0.6, 0.45, 0.4], marker="o", label="train loss")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Training")
ax.legend()
fig.savefig("loss.png", dpi=150, bbox_inches="tight")
```

## [why] Why this matters for AI engineers

- **Look at your data** before modelling: distributions, outliers, relationships, class balance.
- **Monitor training**: learning curves reveal overfitting, divergence and learning-rate problems instantly.
- **Diagnose models**: confusion matrices, ROC/PR curves, residual plots, calibration plots, error analysis by segment.
- **Communicate**: reports and papers need clear, correct figures.
- Every other Python plotting tool you'll use (pandas `.plot`, seaborn) exposes Matplotlib objects for customisation.

## [intuition] The intuition

A Figure is a sheet of paper; Axes are the individual charts you glue onto it. You draw on a specific chart (`ax.plot`) and label that chart (`ax.set_title`). The `pyplot` shortcuts (`plt.plot`) draw on "whichever chart you touched last", convenient for quick sketches but confusing once there are several charts.

## [technical] How it works

### Core plot types

| Method | Use |
|---|---|
| `ax.plot(x, y)` | lines: loss curves, time series |
| `ax.scatter(x, y, c=..., s=...)` | relationships, embeddings coloured by label |
| `ax.hist(x, bins=...)` | distributions |
| `ax.bar(categories, values)` / `barh` | comparisons across categories |
| `ax.boxplot(data)` / `violinplot` | distribution summaries across groups |
| `ax.imshow(matrix, cmap=...)` | images, heatmaps, confusion matrices |
| `ax.errorbar(x, y, yerr=...)` / `fill_between` | uncertainty bands |
| `ax.axhline`, `ax.axvline` | reference lines (thresholds, baselines) |

### Subplots and layout

```pysnippet
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
axes[0, 0].plot(...)
fig.tight_layout()            # or plt.subplots(..., layout="constrained")
```

### Labels, legends, scales, limits

`ax.set(xlabel=..., ylabel=..., title=...)`, `ax.legend()`, `ax.set_xlim`, `ax.set_yscale("log")`, `ax.grid(alpha=0.3)`, `ax.annotate("best", xy=(x, y))`.

### Colours and colormaps

Use perceptually uniform colormaps (`viridis`, `magma`) for continuous values, a diverging map (`RdBu`) for values around zero (correlations), and qualitative palettes (`tab10`) for categories. Add `fig.colorbar(im, ax=ax)` for heatmaps. Remember colour-blind readers: don't rely on red vs green alone.

### Environments

- Scripts: `fig.savefig(...)`; `plt.show()` opens a window.
- Notebooks display figures automatically.
- Headless servers: use the `Agg` backend (`matplotlib.use("Agg")`).
- Close figures in loops (`plt.close(fig)`) to avoid memory growth.

### Good chart practice

Label axes with units; start bar charts at zero; avoid 3D and pie charts for comparisons; one message per chart; consistent colours for the same series across charts.

## [simple] A simple program to start with

Matplotlib draws charts. You need only a few lines.

```python
import matplotlib.pyplot as plt

days = ["Mon", "Tue", "Wed", "Thu"]
visitors = [20, 35, 30, 50]

plt.plot(days, visitors)
plt.title("Visitors each day")
plt.show()
```

**What it does:** `plt.plot` draws the line: the first list goes along the bottom and the second goes up the side. `plt.show()` shows the chart. Try `plt.bar` in place of `plt.plot`.

## [example] Worked example: reading learning curves

Plot train and validation loss per epoch:

- **Both decreasing together** → still learning; train longer.
- **Train decreasing, validation rising after epoch k** → overfitting from epoch k; use early stopping at k, add regularisation or data.
- **Both flat and high** → underfitting; bigger model, better features, higher learning rate.
- **Loss spikes or NaN** → learning rate too high, bad batch, numerical instability.
- **Validation lower than train** → regularisation (dropout) active only in training, or an easier validation set — check for leakage.

## [python] Programs for charts

Press **Run** on any program to see its chart.

### Line chart: change over time

```python
import matplotlib.pyplot as plt

months = ["Jan", "Feb", "Mar", "Apr", "May"]
sales = [120, 135, 128, 160, 182]

plt.plot(months, sales, marker="o")
plt.title("Monthly sales")
plt.xlabel("Month")
plt.ylabel("Sales (thousands)")
plt.show()
```

`marker="o"` puts a dot at each month. `xlabel` and `ylabel` name the two sides.

### Bar chart: compare groups

```python
import matplotlib.pyplot as plt

fruits = ["Apple", "Banana", "Mango"]
sold = [45, 80, 62]

bars = plt.bar(fruits, sold, color="seagreen")
plt.bar_label(bars)
plt.title("Fruit sold today")
plt.ylabel("Pieces")
plt.show()
```

`bar_label` writes the number on top of each bar.

### Histogram: how values are spread

```python
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
heights = rng.normal(165, 8, 500)       # 500 made-up heights

plt.hist(heights, bins=20, edgecolor="white")
plt.title("Heights of 500 people")
plt.xlabel("Height (cm)")
plt.ylabel("Number of people")
plt.show()
```

The heights are put in 20 groups (`bins=20`). A tall bar means that many people have about that height.

### Scatter plot: relation between two values

```python
import matplotlib.pyplot as plt

hours = [1, 2, 3, 4, 5, 6, 7]
marks = [35, 45, 50, 62, 70, 74, 88]

plt.scatter(hours, marks)
plt.title("Study time and marks")
plt.xlabel("Hours studied")
plt.ylabel("Marks")
plt.show()
```

Each dot is one student. The dots go up to the right, so more study goes with higher marks.

### Two lines with a legend

```python
import matplotlib.pyplot as plt

days = [1, 2, 3, 4, 5]
plt.plot(days, [30, 32, 31, 34, 33], label="Chennai")
plt.plot(days, [22, 21, 24, 23, 25], label="Bengaluru")

plt.title("Temperature")
plt.xlabel("Day")
plt.ylabel("Degrees C")
plt.legend()
plt.show()
```

Give each line a `label`. `plt.legend()` then shows which line is which.

### Two charts side by side, saved to a file

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))

left.plot([1, 2, 3], [10, 20, 15])
left.set_title("Visitors")

right.bar(["A", "B"], [5, 8])
right.set_title("Orders")

fig.tight_layout()
fig.savefig("report.png", dpi=150)
plt.show()
```

`subplots(1, 2)` means 1 row with 2 charts. `savefig` saves the picture as a file.

## [mistakes] Common mistakes

- **Missing axis labels, units or legends.**
- **Linear scale for losses spanning orders of magnitude** — use log.
- **Raw-count confusion matrices with imbalanced classes** — normalise per row.
- **Rainbow (`jet`) colormaps** that distort perception.
- **Overplotting** thousands of points — use transparency (`alpha`), smaller markers, or 2-D histograms (`hexbin`).
- **Creating figures in a loop without closing them**, leaking memory.

## [summary] Key takeaways

- A Figure holds one or more Axes; draw with `ax.*` methods (object-oriented style).
- Core plots: `plot`, `scatter`, `hist`, `bar`, `boxplot`, `imshow`; arrange them with `subplots`.
- Label everything, choose scales and colormaps deliberately, and save with `savefig`.
- Learning curves, distributions, embedding scatters and confusion matrices are the ML engineer's essential plots.
