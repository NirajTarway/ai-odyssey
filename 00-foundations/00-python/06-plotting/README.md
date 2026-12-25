# Plotting with Matplotlib, Seaborn and Plotly

*M00 Python for Data Science · Part 0: Foundations · Lesson 6 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/06-plotting/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/06-plotting/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/06-plotting/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/06-plotting/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • use Matplotlib's **figure** and **axes** to draw **line, bar, histogram and scatter** charts<br>• label, annotate, combine (**subplots**) and **save** charts<br>• make statistical charts in one line with **Seaborn**, coloured by group<br>• make **interactive** charts with **Plotly**, including a rotatable **3D scatter**<br>• choose the right chart and avoid misleading ones |
| **Before you start** | [M00-05 pandas essentials](../05-pandas-essentials/) |
| **Time** | about 90 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Palmer Penguins: four measurements of 342 penguins of 3 species (Gorman, Williams and Fraser, 2014; CC0) |

## The picture

![Four charts of the same penguins: bars of penguins per species, a histogram of body mass, a scatter plot of flippers against mass, and a line showing the share at or below each mass.](images/four-basic-charts.png)

*Four charts, four questions: how many, how spread out, how related, and how much is below a value.*

## Why it matters

A table of 342 rows hides its patterns; a chart shows them in a second. Every data project starts by plotting the data, and every later lesson explains its results with charts. Python has three plotting libraries you'll meet everywhere: Matplotlib (full control), Seaborn (statistical charts from a DataFrame) and Plotly (interactive charts).

## Intuition

A Matplotlib **figure** is a sheet of paper; each **axes** is one chart drawn on it, with its own scales and labels. Seaborn and Plotly are shortcuts: you name the DataFrame columns for x, y and colour, and they do the drawing. **Colour is a third dimension**: colouring by a group column can reveal, or reverse, a pattern that the uncoloured chart shows.

## Definitions

| Term | Meaning | Example |
|---|---|---|
| figure, axes | the whole image; one chart inside it | `fig, ax = plt.subplots()` |
| subplots | a grid of axes in one figure | `plt.subplots(2, 2)`, then `axes[0, 1]` |
| histogram, bins | counts of values in equal-width intervals | `ax.hist(values, bins=20)` |
| `hue` / `color` | a column that sets each point's colour | `sns.scatterplot(..., hue="species")` |
| facets, small multiples | the same chart repeated per group or variable | `px.histogram(..., facet_col="species")` |
| figure-level function | a Seaborn function that makes its own figure | `sns.pairplot(penguins)` |

## Results from the lesson

| Question | Answer |
|---|---|
| how heavy are the penguins? | half weigh **4,050 g or less**; about **18% weigh over 5,000 g** |
| flippers and mass | longer flippers go with heavier birds (correlation **0.87**) |
| what makes the right-hand tail of body mass? | the **Gentoos**, a separate heavier group; Adelie and Chinstrap overlap almost completely |
| flipper length by species | Gentoo flippers are longer than nearly all others: only 15 of 219 Adelies and Chinstraps reach 203 mm |
| bill length vs bill depth | **−0.24 for all penguins together, +0.39 to +0.65 within each species**: Simpson's paradox, revealed by colour |
| what separates Adelie from Chinstrap? | **bill length** (seen in the pair plot) |
| mass by island, axis from 3,600 g vs from 0 | Biscoe's bar looks 10 times taller; really Biscoe's penguins are **27% heavier** (4,716 g vs 3,706 g), because Gentoos live only on Biscoe |

## The playground

| Section | What you do |
|---|---|
| Penguins in 3D | rotate a 3D scatter and choose the measurement on each axis from three menus (works without a kernel) |
| Chart builder | choose a chart type, columns and a colour group; see the Seaborn line and the chart |
| How many bins? | slide a histogram from 3 to 150 bins (works without a kernel) |
| Colour changes the story | colour one scatter by species, island or sex and watch the fitted slopes change sign (works without a kernel) |
| Honest axes | move the start of a bar chart's axis and watch a 27% difference look like a tenfold one (works without a kernel) |

<details>
<summary><b>Deep dive: how Plotly charts work in a notebook</b></summary>

A Matplotlib chart is drawn by Python and sent to the notebook as a **picture** (a PNG). A Plotly chart is sent as **data plus instructions** (JSON), and the drawing happens in your browser with JavaScript. That's why you can hover, zoom and rotate without Python doing anything: the browser redraws on its own. It's also why the buttons, menus and sliders in this course's playgrounds work even when no notebook is running. Each button carries the new data or settings with it, prepared in advance.

The cost is size: each Plotly chart carries its data, and a saved HTML file includes the whole plotly.js library (about 5 MB) unless you write it with `include_plotlyjs="cdn"`. For very large datasets (hundreds of thousands of points), a static Matplotlib image or a summary chart is lighter.

Widgets (`ipywidgets`) are different: moving a widget runs Python code again, so they need a running notebook. The playgrounds use widgets where a calculation must be redone, and Plotly controls where everything can be prepared ahead.

</details>

## Summary

- A Matplotlib figure holds axes; draw with `ax.plot/bar/hist/scatter`, label with `ax.set_*`, combine with `plt.subplots`, save with `fig.savefig` before `plt.show()`.
- Seaborn takes a DataFrame and column names; `hue=` colours by group; `pairplot` shows every pair at once.
- Plotly Express makes interactive charts: hover, zoom, facets, 3D, `write_html`.
- Colour by the relevant group before trusting a trend (Simpson's paradox).
- Label axes with units, start bar charts at 0, prefer 2D for explaining and 3D for exploring.

## Further reading

- [Matplotlib: quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html).
- [Seaborn tutorial](https://seaborn.pydata.org/tutorial.html), especially "An introduction to seaborn".
- [Plotly Express in Python](https://plotly.com/python/plotly-express/).
- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), free online.
- Data: [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (Horst, Hill and Gorman).

## Navigation

← Previous: [M00-05 pandas essentials](../05-pandas-essentials/) · ↑ [M00 Python for Data Science](../) · Next: [M00-07 Git and GitHub for learners](../07-git-github/) →
