# Storytelling with data

*M05 EDA & Visualization · Part 2: Data Science · Lesson 8 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/08-storytelling-data/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/08-storytelling-data/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/08-storytelling-data/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/08-storytelling-data/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell charts for **exploring** from charts for **explaining**<br>• structure an analysis as a story: **context, question, finding, so what**<br>• find a finding worth telling, and check that it's bigger than the noise<br>• turn a default chart into one with **one message**: a finding as the title, highlighting, annotations, a source<br>• show **uncertainty** honestly, and keep model output from sounding like cause<br>• write for **non-technical readers**, and put a whole story on one page |
| **Before you start** | [M05-04 Choosing the right chart](../04-choosing-right-chart/) and [M05-05 Visualization best practices](../05-visualization-best-practices/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [World Happiness Report](https://worldhappiness.report/) 2026, the data for Figure 2.1: how people in about 140 countries rate their lives from 0 to 10, three-year averages from 2011 to 2025 (CC BY 4.0; a simulated stand-in offline) |

## The picture

![Line chart of how people rate their lives, 2012 to 2025. Central and Eastern Europe, in orange, rises to 6.4; the average of the other countries stays near 5.6.](images/a-chart-that-tells-a-story.png)

*The same data, the same chart type, but now with a message: a title that says it, one colour, and two notes.*

## Why it matters

An analysis only matters if someone understands it and acts on it. The people who decide (a manager, a client, the public) rarely read notebooks: they read a headline, look at one chart, and maybe a paragraph. Turning an analysis into a clear, honest story is a skill you can learn: find the one finding, show it in one chart, say what it means in plain words, and be honest about what the data can't show.

## Intuition

Exploring is a conversation with the data; explaining is a conversation with a reader. Before you draw anything, write the **big idea**: one sentence with a point of view ("Central and Eastern Europe got happier"), not a topic ("Happiness by country"). Then every choice (which chart, what to highlight, what the title says, what to leave out) serves that sentence.

## Results from the lesson

| Topic | Finding |
|---|---|
| the big picture | of the 141 countries with scores in 2012 and 2025, 86 rose and 55 fell; the median change was +0.20 |
| the finding | all 17 countries of Central and Eastern Europe rose, from 5.3 to 6.4 on average (+1.07); the other 124 countries changed by +0.09 |
| is it real? | half of all year-to-year changes are within ±0.10, and a typical 95% interval is ±0.11: a one-point rise is about ten times the noise |
| robustness | starting from 2015 instead tells the same story: 91 rose and 50 fell, with Serbia the biggest riser (+1.51) and Afghanistan the biggest faller (−1.91) (exercise 1) |
| the biggest falls | Afghanistan −2.6, Zimbabwe −1.5, Venezuela −1.3, Lebanon −1.2; Lebanon's lowest point was 2.4 in 2022 (exercise 3) |
| rankings | in the top 10, 7 of 9 countries have an interval that overlaps the one ranked just above them; Iceland (7.540) and Denmark (7.539) are a tie |
| how precise is a rank? | Germany is 17th, but its interval overlaps 19 countries ranked from 9th to 28th (exercise 2) |

## The playground

| Section | What you do |
|---|---|
| One data set, five stories | choose a message and get the chart designed for it, with the evidence and the caveat |
| Find your own story | spotlight any of 24 countries against all the others, with the change in the title (works without a kernel) |
| Ranks and their uncertainty | every country with its 95% interval: jump to the top, middle or bottom (works without a kernel) |
| Headline tester | write a headline; the tester checks it against five rules of thumb and puts it on the chart |

<details>
<summary><b>Deep dive: what the "explained by" bars mean</b></summary>

The report splits each country's score into parts labelled "explained by" GDP per capita, social support, healthy life expectancy, freedom, generosity and perceptions of corruption, plus "Dystopia + residual". The parts come from a **regression** across countries: it estimates how much each factor is associated with higher scores, on average across the world, and each country's bar multiplies those average effects by how far that country is above an imaginary worst country ("Dystopia") on each factor. So the bars describe a world-wide pattern applied to one country, not causes measured in that country, and the "Dystopia + residual" part, which the six factors don't account for, is large. When a story uses model output like this, say what the model is, and write "linked to" rather than "caused by". Regression itself is covered in [M08](../../../03-machine-learning/08-supervised/).

</details>

## Summary

- Exploring finds the story; explaining tells it. Use different charts for each.
- A story is **context, question, finding, so what**. Write the **big idea** sentence first.
- Check that the finding is real: bigger than the noise, and robust to the obvious objections.
- One chart, one message: the finding as the title, colour only for the story, annotations, a source.
- Be honest about **uncertainty** (ties in rankings) and **causation** (model output isn't cause).
- Write plainly: everyday words, the scale, rounded numbers with comparisons, the finding first.

## Data and citation

The happiness data come from the World Happiness Report and are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Helliwell, J. F., Layard, R., Sachs, J. D., De Neve, J.-E., Aknin, L. B., & Wang, S. (Eds.). (2026). *World Happiness Report 2026*. University of Oxford: Wellbeing Research Centre. The notebooks download the file directly and don't change the published values.

## Further reading

- Cole Nussbaumer Knaflic, *Storytelling with Data* (Wiley, 2015): context, choosing the chart, decluttering, focusing attention, and telling the story.
- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), the chapter "Telling a story and making a point".
- The [World Happiness Report](https://worldhappiness.report/): the full reports explain how the survey and the rankings work.

## Navigation

← Previous: [M05-07 3D visualization](../07-3d-visualization/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-09 Full EDA case study](../09-full-eda-case-study/) →
