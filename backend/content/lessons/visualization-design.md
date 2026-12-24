---
slug: visualization-design
summary: "Make charts that people understand in five seconds."
difficulty: beginner
minutes: 40
prerequisites: [chart-selection]
visualizations: []
next: da-matplotlib
tags: [visualization design, declutter, colour, accessibility, pre-attentive attributes, annotations, misleading charts, data-ink ratio]
practice:
  - q: "List five changes that turn a default spreadsheet bar chart into a clear one."
    solution: "Sort the bars; remove gridlines, borders and the legend (label directly); use one highlight colour and grey for the rest; write a title that states the message; put data labels on (or a light axis) and drop unnecessary decimals; make labels horizontal (use a horizontal bar chart for long names)."
  - q: "Which colour palette type fits each: (a) customer segments; (b) population density; (c) profit vs loss by region?"
    solution: "(a) Categorical (qualitative) — distinct hues, few of them. (b) Sequential — light to dark of one hue. (c) Diverging — two hues meeting at a neutral midpoint (zero)."
  - q: "A chart's y-axis for a bar chart starts at 95, making a 97 vs 99 difference look huge. What's the fix?"
    solution: "Start the bar axis at zero (bar length must be proportional to value). If the small difference matters, show it explicitly — e.g. a dot plot or a chart of the difference — and state the size of the difference in the title."
interview:
  - q: "How do you make a chart accessible?"
    a: "Use colour-blind-safe palettes and don't rely on colour alone (add labels, markers or patterns); ensure sufficient contrast; use readable font sizes; label data directly; write descriptive titles and alt text that state the key insight; avoid red/green-only encodings; and keep the chart simple enough to understand without interaction."
  - q: "Give examples of misleading charts."
    a: "Truncated y-axes on bar charts; dual axes with arbitrary scales suggesting correlation; 3-D effects distorting size; areas or bubbles scaled by radius instead of area; cherry-picked time windows; cumulative charts that always rise; inconsistent intervals on the time axis; per-capita vs absolute confusion; and percentages without denominators."
quiz:
  - kind: mcq
    prompt: "Pre-attentive attributes are:"
    options: ["Attributes users must study carefully", "Visual properties (colour, size, position) the eye notices instantly", "Chart titles", "Axis labels"]
    answer: 1
    explanation: "Use them to direct attention to what matters."
  - kind: mcq
    prompt: "Which palette is best for values that go negative and positive around zero?"
    options: ["Categorical", "Sequential", "Diverging", "Rainbow"]
    answer: 2
    explanation: "Diverging palettes emphasise deviation from a midpoint."
  - kind: mcq
    prompt: "About how common is red-green colour vision deficiency among men of Northern European descent?"
    options: ["0.01%", "About 8%", "50%", "It doesn't exist"]
    answer: 1
    explanation: "Roughly 1 in 12 men — never rely on red vs green alone."
  - kind: mcq
    prompt: "A good chart title:"
    options: ["Repeats the axis labels", "States the main message (the 'so what')", "Is always 'Chart 1'", "Is as short as possible regardless of meaning"]
    answer: 1
    explanation: "e.g. 'Mobile conversion fell 12% after the March release'."
---

## [overview] Design is how the message gets across
A good chart is easy to read in five seconds. You do not need to be an artist. You mostly **take things away**:

- Remove lines, borders and colours that do not help.
- Use one strong colour for the important part, and grey for the rest.
- Write the message in the title: "West sells twice as much", not "Sales by region".
- Write names next to the lines, so nobody has to search.

## [why] Why it matters

Stakeholders are busy. If a chart needs explaining, its message is often lost — or misread. Thoughtful design increases trust (charts look deliberate and consistent), speeds decisions, and avoids accidental deception. These principles apply in every tool: Excel, Python, Power BI, Tableau.

## [intuition] Make the important thing pop

Look at a grid of grey bars with one blue bar: your eye goes to the blue bar **before** you consciously decide to look. That's a **pre-attentive** attribute. Design uses this deliberately: everything is muted except what supports the message. If everything is colourful and bold, nothing stands out.

## [technical] Principles and techniques
### More detail about this topic

Choosing the right chart type is step one. **Design** decides whether the reader sees the message in five seconds or gives up. Good visualisation design:

- **Directs attention** with pre-attentive attributes (colour, size, position).
- **Removes clutter** that competes with the data.
- **Uses colour purposefully** and accessibly.
- **Labels and annotates** so no legend-hunting is needed.
- **Tells the truth** — no distorted scales.


### 1. Declutter (maximise data-ink)
Remove or lighten: chart borders, heavy gridlines, background fills, 3-D, shadows, redundant axis titles, legends (label lines directly), excess decimals, tick marks. Edward Tufte's **data-ink ratio**: most ink should represent data.

### 2. Highlight with pre-attentive attributes
- **Colour**: one accent colour for the focus, grey for context.
- **Size/weight**: thicker line for the key series.
- **Position**: most important chart top-left; key bar first when sorted.
- **Annotation**: a short label at the point of interest ("Price increase").

### 3. Colour
| Palette | Use | Example |
|---|---|---|
| Categorical | distinct groups (≤ 6–8) | segments, channels |
| Sequential | ordered low → high | density, revenue intensity |
| Diverging | above/below a midpoint | profit/loss, vs target |
- Keep colours **consistent** across charts (North is always the same colour).
- Accessibility: colour-blind-safe palettes (e.g. Okabe-Ito, viridis), sufficient contrast, never colour alone — add labels or symbols.
- Avoid rainbow palettes for ordered data (perceptually uneven).

### 4. Axes and scales
- Bars start at zero; lines may zoom (label clearly).
- Use consistent scales across small multiples.
- **Log scales** for multiplicative growth or very wide ranges — label them.
- Sensible tick intervals and units (k, M, %); avoid rotated labels (switch to horizontal bars).

### 5. Text
- **Message title**: the takeaway, not the description ("Online grew 3× faster than stores").
- Subtitle for units, period, definitions.
- Direct labels on lines and bars; source and notes in small text.

### 6. Honesty
Watch for truncated bars, dual axes, area-by-radius bubbles, cherry-picked windows, cumulative totals that hide declines, missing denominators, and inconsistent time intervals.

## [simple] A simple program to start with

Use one strong colour for the important part and grey for the rest.

```python
import matplotlib.pyplot as plt

regions = ["North", "South", "East", "West"]
sales = [40, 35, 30, 80]
colours = ["lightgrey", "lightgrey", "lightgrey", "green"]

plt.bar(regions, sales, color=colours)
plt.title("West sells twice as much as any other region")
plt.show()
```

**What it does:** Your eye goes straight to the green bar. The title says the message, not only "Sales by region".

## [example] Worked example: before and after

**Before**: a default chart of quarterly revenue by 6 regions — rainbow colours, legend on the right, gridlines, title "Revenue by Region".

**After**:
- Title: "West overtook South to become the #2 region in Q4".
- Grey lines for 4 regions, blue for West, orange for South, direct labels at line ends.
- Light horizontal gridlines only, no border, values in k.
- An annotation at Q3: "New West warehouse opened".

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

quarters = ["Q1", "Q2", "Q3", "Q4"]
rev = pd.DataFrame({
    "North": [410, 420, 425, 430], "South": [330, 335, 332, 338], "West": [250, 285, 330, 365],
    "East": [300, 298, 305, 302], "Central": [220, 225, 228, 230], "Islands": [90, 92, 95, 94],
}, index=quarters)

fig, (before, after) = plt.subplots(1, 2, figsize=(13, 4.8))

# BEFORE: defaults, rainbow, legend, gridlines, descriptive title
for col in rev:
    before.plot(quarters, rev[col], marker="o", label=col)
before.grid(True)
before.legend()
before.set_title("Revenue by Region")
before.set_ylabel("Revenue")

# AFTER: grey context, two highlighted series, direct labels, message title, annotation
colours = {"West": "#0969da", "South": "#d4700a"}
for col in rev:
    c = colours.get(col, "#c3c8cf")
    after.plot(quarters, rev[col], color=c, lw=2.8 if col in colours else 1.4)
    after.text(3.08, rev[col].iloc[-1], f"{col} {rev[col].iloc[-1]}k", color=c if col in colours else "#8c959f",
               va="center", fontsize=9, weight="bold" if col in colours else "normal")
after.annotate("New West warehouse", xy=(2, 330), xytext=(0.6, 380),
               arrowprops=dict(arrowstyle="->", color="#57606a"), fontsize=9, color="#57606a")
after.set_title("West overtook South to become the #2 region in Q4", loc="left", fontsize=12, weight="bold")
after.text(0, 1.01, "Quarterly revenue, thousands", transform=after.transAxes, fontsize=9, color="#57606a")
after.spines[["top", "right", "left"]].set_visible(False)
after.yaxis.grid(True, color="#eaeef2")
after.set_axisbelow(True)
after.tick_params(left=False)
after.set_xlim(-0.2, 3.9)
fig.tight_layout()
plt.show()

# Truncated axis demo: the same two numbers, two impressions
a, b = 97, 99
print(f"Real difference: {b - a} points ({(b / a - 1):.1%}).")
print(f"With the bar axis starting at 95, bar B looks {(b - 95) / (a - 95):.1f}x as long as bar A.")
```

The "after" chart answers the question at a glance, and the console output quantifies a classic distortion: with a bar axis starting at 95, a 2% difference makes one bar look twice as long as the other.

## [mistakes] Common mistakes

- **Default styling** left unchanged (legends, gridlines, rainbow colours).
- **Everything highlighted** — nothing stands out.
- **Descriptive titles** ("Sales by month") instead of the message.
- **Colour meaning changing** between charts on the same page.
- **Red/green-only** encodings.
- **Truncated bar axes, dual axes, area-by-radius** distortions.
- **Too many decimals and rotated labels.**

## [summary] Summary
- Remove everything that does not help the reader.
- One strong colour shows people where to look.
- Do not use only red and green to show a difference, because some people cannot tell them apart.
