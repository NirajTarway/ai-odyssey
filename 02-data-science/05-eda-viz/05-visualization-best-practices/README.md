# Visualization best practices

*M05 EDA & Visualization · Part 2: Data Science · Lesson 5 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/05-visualization-best-practices/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/05-visualization-best-practices/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/05-visualization-best-practices/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/05-visualization-best-practices/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • take a cluttered chart apart and rebuild it: less ink, the right chart type, an honest axis<br>• choose **qualitative, sequential or diverging** palettes, and check them for colour-vision deficiency<br>• explain why rainbow (jet) colour scales mislead and viridis doesn't<br>• write titles that state findings, label lines directly and spend colour on the story<br>• recognise charts made misleading by **two y axes**, aspect ratio and 3D |
| **Before you start** | [M05-04 Choosing the right chart](../04-choosing-right-chart/) and the [basic charts of M00-06](../../../00-foundations/00-python/06-plotting/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Gapminder](https://www.gapminder.org/data/): life expectancy, GDP per capita and population for 142 countries, every five years from 1952 to 2007 (1,704 rows, bundled with Plotly, so it works offline) |

## The picture

![Line chart of life expectancy by continent. Africa is orange, with a note that it stalled in the late 1980s; the other continents are grey.](images/one-line-in-colour.png)

*One message, one colour. The title says what to see, and the labels sit next to the lines.*

## Why it matters

The right chart type is only half the job. The same line chart can be clear or confusing depending on its colours, labels, title and axes, and some design choices actively mislead: a second y axis lets the designer decide where two lines cross, and red against green carries little information for the roughly 8% of men with red-green colour-vision deficiency. Good design makes the finding obvious and honest.

## Intuition

Every mark on a chart should earn its place. Start from what the reader should take away, write it as the title, then remove anything that doesn't help them see it: borders, backgrounds, legends that labels could replace, colour that doesn't mean anything. Use colour for one job at a time, and make sure the chart still works for a colour-blind reader or in greyscale.

## Results from the lesson

| Topic | Finding |
|---|---|
| the chart to fix | eight problems in one everyday bar chart, from a grey background and a truncated axis to a title that says nothing |
| colour-blind safety | with deuteranopia, the default red and green differ by ΔE 7 (normally 120); Okabe-Ito orange and green stay at 66 (normally 89) |
| rainbow scales | jet's lightness rises and falls again, so its two ends look alike in greyscale; viridis rises steadily |
| diverging scale | five-year changes for 16 countries range from −20.4 years (Rwanda, 1987–92) to +19.7 (Cambodia, 1977–82), on a scale centred on zero |
| the finished chart | Africa's median life expectancy rose from 38.8 (1952) to 51.6 (1987), then stalled: 52.9 in 2007, while the other continents kept gaining |
| two y axes | the same Japan data looks like "wealth and health rise in step" or "health overtakes wealth around 1980", depending only on the right-hand scale |
| 3D bars | Asia (72.4) against the Americas (72.9) is guesswork in 3D, immediate in sorted 2D bars |

## The playground

| Section | What you do |
|---|---|
| Fix this chart | slide from the cluttered chart to the finished one, applying the eight fixes one at a time (works without a kernel) |
| Your own combination | switch six fixes on and off independently (declutter, line chart, safe colours, direct labels, finding title, highlight) |
| Colour-vision tester | see six palettes with normal vision, deuteranopia, protanopia and in greyscale, with the smallest ΔE between any two of their colours |
| The dual-axis trick | change only the right-hand axis range and watch the lines first "cross" in 1962, 1977 or 1997, or never (works without a kernel) |
| Aspect ratio | the same trend in a wide, banked or tall box (works without a kernel) |

<details>
<summary><b>Deep dive: measuring colour difference</b></summary>

RGB numbers don't match how different two colours look: equal steps in RGB can be large or tiny to the eye. The **CIE Lab** colour space was designed so that distances roughly match perceived differences. L* is lightness (0 black, 100 white), a* runs from green to red, b* from blue to yellow. The simplest difference, **ΔE (CIE76)**, is the straight-line distance between two colours in Lab; a ΔE of about 2 is just noticeable side by side, and below about 10 two colours in a chart are easily confused. To check colour-blind safety, the lesson first transforms each colour with the matrices of Machado, Oliveira and Fernandes (2009), which simulate how a person with deuteranopia or protanopia sees it, then measures ΔE. Lightness (L*) is all that survives in greyscale, which is why a good sequential scale changes steadily in L*.

</details>

## Summary

- Remove ink that isn't data; keep what helps reading values.
- Colour has three jobs (categories, amounts, differences from a midpoint): pick qualitative, sequential or diverging palettes accordingly, and make them colourblind-safe.
- Titles state findings; axes have units; lines get direct labels; colour marks the story.
- Watch the axes: bars from zero, one y axis, an honest aspect ratio.
- No 3D unless the third dimension is data.

## Further reading

- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), especially the chapters on colour scales, common pitfalls of colour use, and titles and captions.
- Masataka Okabe and Kei Ito, [Color Universal Design](https://jfly.uni-koeln.de/color/) (2008), the source of the Okabe-Ito palette.
- Nathaniel Smith and Stéfan van der Walt, [A Better Default Colormap for Matplotlib](https://www.youtube.com/watch?v=xAoljeRJ3lU) (SciPy 2015), the talk that introduced viridis.
- Edward Tufte, *The Visual Display of Quantitative Information* (2nd ed., 2001), on data-ink and chartjunk.

## Navigation

← Previous: [M05-04 Choosing the right chart](../04-choosing-right-chart/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-06 Interactive visualization with Plotly](../06-interactive-visualization-plotly/) →
