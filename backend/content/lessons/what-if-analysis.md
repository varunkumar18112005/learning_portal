---
slug: what-if-analysis
summary: Building decision models in spreadsheets — inputs, calculations and outputs; break-even analysis; Goal Seek; Scenario Manager; one- and two-variable data tables for sensitivity; tornado-style sensitivity; Solver for optimisation; and Monte Carlo simulation for uncertainty.
difficulty: intermediate
minutes: 45
prerequisites: [excel-dashboards]
visualizations: []
next: da-sql
tags: [what-if analysis, goal seek, scenario manager, data tables, sensitivity analysis, solver, break-even, monte carlo]
practice:
  - q: "Price 25, variable cost 15 per unit, fixed costs 40,000 per month. What is the break-even volume? How would you find it with Goal Seek?"
    solution: "Break-even = fixed / (price − variable cost) = 40,000 / 10 = 4,000 units. Goal Seek: Set cell = Profit (=Units*(Price−VarCost)−Fixed), To value = 0, By changing cell = Units."
  - q: "What is the difference between Goal Seek and Solver?"
    solution: "Goal Seek changes one input to make one output hit a target value. Solver optimises (maximises/minimises) an output by changing several inputs subject to constraints, e.g. allocating a budget across channels under limits."
  - q: "Your model's profit depends on price, volume and cost. How would you show which input matters most?"
    solution: "Sensitivity analysis: vary each input by the same realistic range (e.g. ±10% or low/high estimates) while holding others at base, record the profit change, and sort the bars from largest to smallest swing — a tornado chart. Data tables automate the calculations."
interview:
  - q: "How would you model the impact of a 5% price increase on profit?"
    a: "Build a model with clearly separated inputs (price, volume, unit cost, fixed costs, and a price elasticity assumption for how volume responds), calculations and outputs. Run scenarios (base, price +5% with expected elasticity, pessimistic elasticity) via Scenario Manager or a data table varying price and elasticity, show the profit range, the break-even elasticity (Goal Seek), and state the assumptions clearly. Ideally validate the elasticity assumption with past price changes or a test."
  - q: "What is sensitivity analysis and why is it useful?"
    a: "It measures how much an output changes when inputs change. It shows which assumptions drive the result, where better data would be most valuable, and how robust a decision is — e.g. 'the project stays profitable unless volume falls more than 18% below forecast'."
quiz:
  - kind: mcq
    prompt: "Goal Seek is used to:"
    options: ["Find the input value that makes an output reach a target", "Maximise profit with constraints", "Create a pivot table", "Clean data"]
    answer: 0
    explanation: "One input, one target output."
  - kind: mcq
    prompt: "A two-variable data table shows:"
    options: ["A pivot of raw data", "An output for every combination of two inputs", "Two charts", "Two scenarios only"]
    answer: 1
    explanation: "Rows = values of input 1, columns = values of input 2."
  - kind: mcq
    prompt: "Solver differs from Goal Seek because it can:"
    options: ["Only change one cell", "Change multiple inputs to optimise an objective under constraints", "Only work on text", "Create charts"]
    answer: 1
    explanation: "Solver is an optimiser."
  - kind: numeric
    prompt: "Fixed costs 30,000; price 50; variable cost 20. Break-even units?"
    answer: 1000
    tolerance: 0
    explanation: "30,000 / (50 − 20) = 1,000."
  - kind: mcq
    prompt: "A Monte Carlo simulation in a model:"
    options: ["Uses one best guess per input", "Samples inputs from distributions many times to get a distribution of outcomes", "Removes uncertainty", "Is only for casinos"]
    answer: 1
    explanation: "It quantifies risk, e.g. probability of a loss."
---

## [overview] Answering "what if?"

Managers constantly ask forward-looking questions: *What if we raise prices 5%? How many units must we sell to break even? Which costs matter most? How should we split the budget?* Spreadsheets have built-in tools for these:

- **Goal Seek** — find the input that hits a target output.
- **Scenario Manager** — save and compare named sets of inputs (base / best / worst).
- **Data Tables** — compute an output across a range of one or two inputs (sensitivity).
- **Solver** — optimise an output by changing many inputs under constraints.
- **Monte Carlo simulation** — sample uncertain inputs many times to see the range of outcomes.

## [why] Why analysts build models

Historical analysis tells you what happened; decisions are about the future. A transparent model lets stakeholders explore assumptions themselves, shows which assumptions actually matter, and replaces "I think" with "under these assumptions, the outcome is X, and it changes by Y if Z is wrong".

## [intuition] Turning the knobs

Think of a model as a machine with **knobs** (inputs: price, volume, cost) and **dials** (outputs: revenue, profit). Each tool turns knobs differently:
- Goal Seek: "turn the *volume* knob until the *profit* dial reads 0."
- Data table: "turn the *price* knob through 10 positions and record the dial each time."
- Scenarios: "set all knobs to the 'pessimistic' preset."
- Solver: "turn all knobs, within limits, to make the dial as high as possible."

## [technical] Model structure and tools

### Model structure
1. **Inputs** (blue font by convention), each labelled with units and source.
2. **Calculations** referencing inputs only — no hard-coded numbers.
3. **Outputs** — the decision metrics.
4. **Checks** — sanity tests (margins between 0 and 100%, totals add up).

### Break-even
Profit = Units × (Price − Variable cost) − Fixed costs.
Break-even units = Fixed costs / (Price − Variable cost). The denominator is the **contribution margin** per unit.

### Goal Seek (Data → What-If Analysis → Goal Seek)
Set cell (output, must contain a formula) → To value → By changing cell (an input). Examples: break-even volume; the price needed for a 20% margin; the conversion rate needed to hit a revenue target.

### Scenario Manager
Store named input sets (Base, Optimistic, Pessimistic) and generate a summary table comparing outputs. In Google Sheets, a scenario selector cell with `CHOOSE`/`XLOOKUP` from a scenario table does the same job.

### Data Tables (sensitivity)
- **One-variable**: a column of input values, the output formula at the top; Data Table with *Column input cell* = the input.
- **Two-variable**: input 1 down the side, input 2 across the top, output formula in the corner; set both input cells.
Display with conditional colour scales to see where profit turns negative.

### Tornado sensitivity
Vary each input from low to high estimate (others at base), record the output swing, sort by swing size. The top bars are the assumptions worth researching.

### Solver (add-in)
Objective (max/min a cell), variable cells, constraints (budget ≤ 100k, each channel ≤ 50k, integers…). Uses linear or non-linear optimisation. Typical uses: budget allocation, product mix, staff scheduling.

### Monte Carlo
Replace single-value inputs with distributions (`=NORM.INV(RAND(), mean, sd)`), recalculate thousands of times (a data table of iterations), and summarise: average profit, 5th–95th percentile range, probability of a loss.

## [example] Worked example: launching a subscription box

Inputs: price 30/month, variable cost 18/box, fixed costs 24,000/month, expected subscribers 2,500 (uncertain: 1,500–3,500), cost may rise 10%.

- Base profit = 2,500 × 12 − 24,000 = 6,000.
- Break-even subscribers = 24,000 / 12 = 2,000 (Goal Seek).
- Data table: profit by price (26–34) × subscribers (1,500–3,500).
- Monte Carlo: probability of a monthly loss given subscriber and cost uncertainty.

## [python] What-if tools in practice

### In Excel: a small profit model

```text
        A                    B
1   Price                    30
2   Cost per unit            18
3   Fixed cost               24000
4   Units sold               2500
5   Profit                   =B4*(B1-B2)-B3
```

- **Goal Seek:** choose **Data → What-If Analysis → Goal Seek**. Set `B5` to `0` by changing `B4`. Excel finds the number of units you must sell to break even.
- **Data table:** write some prices down a column and unit numbers across a row, put `=B5` in the corner, select the whole block and choose **Data → What-If Analysis → Data Table**. Use `B4` as the row input and `B1` as the column input.
- **Scenarios:** choose **Data → What-If Analysis → Scenario Manager** to save a best case and a worst case.

### The same idea in Python

Below is the same analysis in Python, which you can run in the browser.
