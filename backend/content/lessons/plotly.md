---
slug: plotly
summary: Plotly creates interactive charts — hover, zoom, filter — that run in browsers and dashboards. Plotly Express turns a DataFrame into an interactive scatter, line or 3-D embedding plot in one call, ideal for exploring embeddings, experiment results and monitoring data.
difficulty: beginner
minutes: 30
prerequisites: [pandas, matplotlib]
visualizations: []
next: scikit-learn
tags: [plotly, interactive visualization, plotly express, dashboards, dash, embeddings]
practice:
  - q: "Create an interactive scatter plot of 2-D text embeddings coloured by cluster where hovering shows the original text."
    solution: "import plotly.express as px\nfig = px.scatter(df, x='x', y='y', color='cluster', hover_data=['text'])\nfig.show()  # or fig.write_html('embeddings.html')"
  - q: "How would you share an interactive Plotly chart with a colleague who doesn't use Python?"
    solution: "fig.write_html('report.html', include_plotlyjs='cdn') produces a standalone HTML file that opens in any browser with full interactivity. For static reports use fig.write_image('chart.png') (requires the kaleido package)."
  - q: "Plot validation accuracy against learning rate for 50 runs, with a log-scaled x-axis, colouring by batch size and showing the run id on hover."
    solution: "px.scatter(runs, x='lr', y='val_acc', color='batch_size', hover_data=['run_id'], log_x=True)"
interview:
  - q: "When would you choose Plotly over Matplotlib?"
    a: "When interactivity adds value: exploring dense data (zooming into embedding clusters, hovering to read individual examples), dashboards and web apps (Dash, Streamlit), sharing explorable HTML reports, and 3-D plots. Matplotlib remains better for publication-quality static figures, fine-grained control, and environments where JavaScript isn't available."
  - q: "How would you visualise a sentence-embedding space to debug a semantic search system?"
    a: "Embed a sample of documents and queries, reduce to 2-D or 3-D with UMAP/t-SNE/PCA, and plot interactively with Plotly: colour by label, source or cluster, and show the text on hover. Look for mixed clusters (labels the model can't separate), outliers (bad or duplicate documents) and queries landing far from their relevant documents. Remember that 2-D projections distort distances, so confirm findings with actual similarity scores."
quiz:
  - kind: mcq
    prompt: "Plotly Express (px) is:"
    options: ["A low-level graphics API", "A high-level API that builds interactive figures from DataFrames in one call", "A database", "A matplotlib style"]
    answer: 1
    explanation: "px.scatter, px.line, px.histogram, ..."
  - kind: mcq
    prompt: "The hover_data argument:"
    options: ["Changes colours", "Adds extra columns to the tooltip shown on hover", "Filters rows", "Sets the axis range"]
    answer: 1
    explanation: "Great for inspecting individual points."
  - kind: mcq
    prompt: "fig.write_html('chart.html') produces:"
    options: ["A static PNG", "An interactive chart viewable in a browser", "A CSV file", "A Python script"]
    answer: 1
    explanation: "Self-contained interactivity."
  - kind: mcq
    prompt: "Which Plotly-based framework builds interactive web dashboards in Python?"
    options: ["Dash", "Flask-Plot", "Seaborn", "Bokeh-lite"]
    answer: 0
    explanation: "Dash, by Plotly (Streamlit and Gradio are alternatives)."
---

## [overview] What is Plotly?

**Plotly** is a library for **interactive** charts rendered in the browser with JavaScript: you can hover to see values, zoom, pan, toggle series in the legend and rotate 3-D plots.

Two APIs:

- **Plotly Express** (`plotly.express as px`): one-call charts from DataFrames — the one you'll use most.
- **Graph Objects** (`plotly.graph_objects as go`): lower-level control over every trace and layout setting.

```pysnippet
import plotly.express as px
fig = px.scatter(df, x="x", y="y", color="label", hover_data=["text"], title="Embeddings")
fig.show()                      # notebook / browser
fig.write_html("embeddings.html")
```

## [why] Why this matters for AI engineers

- **Embedding exploration**: hover over points in a 2-D/3-D projection to read the actual text or image label — the fastest way to debug semantic search and clustering.
- **Experiment analysis**: interactive scatter plots of hyperparameters vs metrics; parallel-coordinates plots for sweeps.
- **Dashboards**: Dash, Streamlit and Gradio display Plotly figures for model monitoring and demos.
- **Shareable reports**: a single HTML file anyone can explore.

## [intuition] The intuition

A Matplotlib chart is a printed photograph; a Plotly chart is a map app. With the photo you see what the author framed. With the map you can zoom into the neighbourhood you care about, tap any point to see what's there, and hide layers you don't need.

## [technical] How it works

### Plotly Express essentials

| Function | Use |
|---|---|
| `px.scatter(df, x, y, color, size, hover_data, facet_col)` | relationships, embeddings |
| `px.scatter_3d(...)` | 3-D embedding projections |
| `px.line(df, x, y, color)` | training curves, time series |
| `px.histogram(df, x, color, nbins, marginal="box")` | distributions |
| `px.box`, `px.violin`, `px.strip` | group comparisons |
| `px.imshow(matrix, text_auto=True)` | heatmaps, confusion matrices |
| `px.parallel_coordinates(df, color=...)` | hyperparameter sweeps |
| `px.bar`, `px.pie`, `px.sunburst`, `px.treemap` | categories and hierarchies |

Common arguments: `color`, `symbol`, `size`, `hover_name`, `hover_data`, `facet_col`/`facet_row`, `animation_frame`, `log_x`/`log_y`, `labels`, `title`, `template="plotly_white"`.

### Figures are data

A figure is a JSON-like structure: `fig.data` (traces) + `fig.layout`. Modify with `fig.update_layout(...)`, `fig.update_traces(marker_size=5)`, `fig.add_hline(y=0.9)`, `fig.add_trace(go.Scatter(...))`.

### Output

- `fig.show()` in notebooks.
- `fig.write_html("f.html", include_plotlyjs="cdn")` for shareable interactive files.
- `fig.write_image("f.png")` for static images (needs the `kaleido` package).
- `fig.to_json()` to send to a web front-end.

### Performance

Tens of thousands of points are fine; for hundreds of thousands use `render_mode="webgl"` (`px.scatter` uses WebGL automatically for large data), sample, or aggregate (density heatmaps).

### Dashboards

**Dash** wraps Plotly figures in a reactive web app with callbacks (dropdown → filtered chart). **Streamlit** (`st.plotly_chart(fig)`) and **Gradio** are quicker alternatives for ML demos.

## [simple] A simple program to start with

Plotly makes charts that react to the mouse. It stores the chart as plain data, and your web browser draws it.

```python
import json

chart = {
    "type": "bar",
    "x": ["Apple", "Mango"],
    "y": [45, 60],
}
print(json.dumps(chart, indent=2))
print("Mouse on Mango shows:", chart["y"][chart["x"].index("Mango")])
```

```output
{
  "type": "bar",
  "x": [
    "Apple",
    "Mango"
  ],
  "y": [
    45,
    60
  ]
}
Mouse on Mango shows: 60
```

**What it does:** The web page has all the numbers, not only a picture. So it can show the exact value when you move the mouse over a bar.

## [example] Worked example: debugging semantic search

1. Embed 2,000 support articles and 200 real user queries.
2. Project with UMAP to 2-D; store `x`, `y`, `kind` (article/query), `topic` and `text` in a DataFrame.
3. `px.scatter(df, x="x", y="y", color="topic", symbol="kind", hover_data=["text"])`.
4. Zoom into a region where "billing" and "refunds" articles mix: hovering reveals duplicated boilerplate text dominating both embeddings → strip boilerplate before embedding.
5. Several queries sit far from any article: hovering shows they're in Spanish → add multilingual embeddings or translation.

## [python] Programs for Plotly

Plotly is not available in the browser sandbox. To run these on your computer, first install it with `pip install plotly`. Each chart opens in your web browser, where you can hover, zoom and hide groups.

### Interactive line chart

```python
import pandas as pd
import plotly.express as px

sales = pd.DataFrame({
    "month": ["Jan", "Feb", "Mar", "Jan", "Feb", "Mar"],
    "shop": ["North", "North", "North", "South", "South", "South"],
    "sales": [120, 135, 128, 90, 110, 140],
})

fig = px.line(sales, x="month", y="sales", color="shop", markers=True, title="Sales by shop")
fig.show()
```

Click a name in the legend to hide or show that line.

### Scatter plot with extra details on hover

```python
import pandas as pd
import plotly.express as px

phones = pd.DataFrame({
    "model": ["A1", "B2", "C3", "D4"],
    "price": [12000, 18000, 35000, 60000],
    "rating": [3.9, 4.2, 4.4, 4.7],
    "sold": [500, 420, 150, 60],
})

fig = px.scatter(phones, x="price", y="rating", size="sold", hover_name="model",
                 title="Price and rating")
fig.show()
```

`size="sold"` makes the dot bigger when more phones were sold. Move the mouse over a dot to see its name.

### Bar chart

```python
import plotly.express as px

fig = px.bar(x=["Apple", "Banana", "Mango"], y=[45, 80, 62],
             labels={"x": "Fruit", "y": "Pieces sold"}, title="Fruit sold today")
fig.show()
```

`x` holds the names, `y` holds the numbers, and `labels` gives the two sides better names.

### Heatmap with values

```python
import plotly.express as px

visitors = [[20, 35, 50],
            [25, 40, 80]]

fig = px.imshow(visitors, text_auto=True, x=["Morning", "Noon", "Evening"],
                y=["Weekday", "Weekend"], title="Visitors")
fig.show()
```

Each number becomes a coloured square, so the busiest time is easy to see.

### Save a chart as a web page

```python
import plotly.express as px

fig = px.pie(names=["Rent", "Food", "Travel"], values=[12000, 6000, 2500], title="Monthly budget")
fig.write_html("budget.html")
```

Anyone can open `budget.html` in a browser. They do not need Python.

## [mistakes] Common mistakes

- **Plotting hundreds of thousands of points without WebGL or sampling**, freezing the browser.
- **Trusting 2-D projections of embeddings** as exact distance maps — UMAP/t-SNE distort global structure.
- **Huge HTML files** from embedding the full plotly.js library repeatedly — use `include_plotlyjs="cdn"`.
- **Interactive charts in contexts that need static images** (PDF reports) — export PNG/SVG.
- **Too many colours/categories** in one plot; facet instead.

## [summary] Key takeaways

- Plotly produces interactive, browser-based charts; Plotly Express builds them from DataFrames in one call.
- Hover, zoom and legend toggling make it ideal for embeddings, sweeps and monitoring.
- Figures are data: update layouts and traces, export HTML or images.
- Pair with Dash, Streamlit or Gradio for dashboards and ML demos.
