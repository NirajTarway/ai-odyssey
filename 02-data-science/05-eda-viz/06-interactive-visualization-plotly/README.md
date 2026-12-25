# Interactive visualization with Plotly

*M05 EDA & Visualization · Part 2: Data Science · Lesson 6 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/06-interactive-visualization-plotly/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/06-interactive-visualization-plotly/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/06-interactive-visualization-plotly/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/06-interactive-visualization-plotly/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain what a Plotly figure is made of (**data, layout, frames**) and build one with `plotly.express` and with `graph_objects`<br>• write hover text that answers questions (`hover_name`, `custom_data`, `hovertemplate`, unified hover)<br>• animate a chart over time, and fix the axis-range bug<br>• split a chart into **facets**, with shared or independent axes<br>• add buttons, dropdowns and sliders that work **without Python running**, and connect charts to **ipywidgets** when Python must compute<br>• export a chart as a single HTML file |
| **Before you start** | [M05-04 Choosing the right chart](../04-choosing-right-chart/) and [M05-05 Visualization best practices](../05-visualization-best-practices/) |
| **Time** | about 80 minutes for the lesson, 70 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Gapminder](https://www.gapminder.org/data/): life expectancy, GDP per capita and population for 142 countries, every five years from 1952 to 2007 (1,704 rows, bundled with Plotly, so it works offline) |

## The picture

![Bubble chart of 142 countries in 2007: life expectancy rises with GDP per person on a log scale; bubbles are sized by population and coloured by continent.](images/wealth-and-health.png)

*In the notebook you can hover over every bubble, zoom, switch the axis and highlight a continent.*

## Why it matters

A static chart shows the one view its author chose. An interactive chart lets readers ask their own questions: which country is that dot, what's in this crowded corner, how did it change over time? For exploring data with many points, groups or years, that's often the fastest way to find what matters. Plotly does this in a few lines, and the result works in a notebook, in Colab, or as one HTML file anyone can open.

## Intuition

A Plotly figure is a description, not a picture: a tree of settings (traces of data, a layout, optional animation frames) that a JavaScript library draws in the browser. Because the browser holds the whole description, it can redraw instantly when you hover, zoom, press a button or move a slider, with no Python involved. Python is needed only when a control must compute something that isn't already in the figure.

## Results from the lesson

| Topic | Finding |
|---|---|
| anatomy | `px.scatter(..., color="continent")` makes 5 traces, one per continent: that's what the legend toggles |
| animation bug | `px` fits the axes to the first frame: no country lived longer than 72.7 years in 1952, but 63 of 142 did by 2007, so their bubbles leave the chart unless the ranges are fixed |
| frames by hand | Asia's population grew from 1.40 to 3.81 billion between 1952 and 2007, Africa's from 0.24 to 0.93 billion |
| facets | with independent scales, Africa's median GDP per capita visibly fell from 1972 to 1992 |
| ipywidgets | with a 100-million minimum population, 10 countries remain in 2007, median life expectancy 71.5 years (71.9 for all 142), recomputed by Python |
| export | the animated chart is about 5 MB as a standalone HTML file and about 0.15 MB with plotly.js loaded from a CDN |

## The playground

| Section | What you do |
|---|---|
| Chart builder | choose x, y and log or linear axes from menus (works without a kernel) |
| Hover lab | compare four hover modes on one line chart; zoom with the range slider (works without a kernel) |
| Animation studio | play 55 years at three speeds, on a log or linear axis; find Rwanda's 1992 drop (works without a kernel) |
| Linked selection | select countries in one panel of a scatter matrix and see them in every panel (works without a kernel) |
| Export your chart | save the chart builder as an HTML file |

<details>
<summary><b>Deep dive: where Plotly charts run</b></summary>

`fig.show()` turns the figure into JSON and hands it to a **renderer**, which embeds it in the notebook output with the plotly.js library. From then on, the browser does all the drawing: hover, zoom, legend clicks, `updatemenus` and `sliders` (methods `restyle`, `relayout`, `update`, `animate`) and animation frames all run in JavaScript. That's why an exported HTML file keeps working, and why such controls can only switch between data already stored in the figure. A `FigureWidget` is different: it's an ipywidget with a live connection to the Python kernel, so Python can change its data after it's drawn, and it can send events (clicks, selections) back to Python. That connection needs a running kernel and a notebook front end that supports custom widgets: in plotly 6 and later it's built on the `anywidget` package, and in Colab it needs `google.colab.output.enable_custom_widget_manager()`. For apps that people use without a notebook, the same figures go into a dashboard framework such as Dash or Streamlit.

</details>

## Summary

- A Plotly figure is **data** (traces), **layout** and optional **frames**. `px` builds it from a DataFrame; the `update_*` methods refine any figure.
- Hover: `hover_name`, `hover_data`, `custom_data` + `hovertemplate`; `hovermode="x unified"` for lines.
- Animation: `animation_frame` + `animation_group`, and fix the axis ranges.
- Facets: `facet_col`, `facet_col_wrap`; shared axes by default.
- Browser-side controls need no kernel; ipywidgets + `FigureWidget` when Python must compute.
- `write_html(include_plotlyjs="cdn")` shares a chart as one small file.

## Further reading

- The [Plotly Python documentation](https://plotly.com/python/), especially the pages on [Plotly Express](https://plotly.com/python/plotly-express/), [hover text and formatting](https://plotly.com/python/hover-text-and-formatting/), [animations](https://plotly.com/python/animations/) and [custom buttons](https://plotly.com/python/custom-buttons/).
- The [figure reference](https://plotly.com/python/reference/), every property of every trace and layout setting.
- [d3-format](https://d3js.org/d3-format), the number formats used in hover templates and tick labels.
- Hans Rosling's talk [The best stats you've ever seen](https://www.ted.com/talks/hans_rosling_the_best_stats_you_ve_ever_seen) (2006), the animated bubble chart that inspired the Gapminder example.

## Navigation

← Previous: [M05-05 Visualization best practices](../05-visualization-best-practices/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-07 3D visualization: when it helps and when it hurts](../07-3d-visualization/) →
