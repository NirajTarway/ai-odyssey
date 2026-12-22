# Self-check quiz

*M00 Python for Data Science · Part 0: Foundations · Lesson 8 of 8*

| Notebook | Open |
|---|---|
| Recap: M00 in one notebook | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/08-self-check-quiz/lesson.ipynb) |
| Concept quiz and flashcards | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/08-self-check-quiz/interactive.ipynb) |
| **Practical quiz** (marked automatically) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/08-self-check-quiz/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/08-self-check-quiz/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will** | • review the whole of M00 in one runnable notebook<br>• answer **18 practical questions** on real data, marked automatically, with the lesson to revisit for each wrong answer<br>• answer **15 concept questions** with instant feedback, and predict the output of 10 code snippets |
| **Before you start** | M00 lessons [1](../01-setup/) to [7](../07-git-github/), or some Python experience if you're taking the skip test |
| **Time** | about 30 minutes for the recap, 60 for the practical quiz, 20 for the concept quiz |
| **Compute** | any computer, or Colab |
| **Data** | the restaurant **tips** (244 meals; from seaborn's data repository, with Plotly's bundled copy as a fallback) |

## Why it matters

Every later lesson assumes you can load a table, select and summarise it, and chart it without stopping to look up the syntax. The quiz tells you whether that's true, and if not, **exactly which lesson to revisit**. It's better to find a gap now than in the middle of a statistics lesson.

## How to use it

| You are... | Do this |
|---|---|
| finishing M00 | read the recap, then take the practical quiz and the concept quiz |
| new here and you already know some Python (the **skip test**) | take the **practical quiz** first, without opening the lessons; searching the Python, NumPy or pandas documentation is fine |
| unsure about one topic | jump to that section of the recap; each section ends with a link to the full lesson |

**Scoring the practical quiz:**

| Score (out of 18) | What next |
|---|---|
| **16-18** | skip the rest of M00 and start [M01 Statistics](../../../01-math/01-statistics/); glance at any lesson the marker lists |
| **12-15** | revisit the lessons the marker lists, then retake the quiz |
| **0-11** | work through M00 in order, starting with the earliest lesson listed |

## What the quiz covers

| Questions | Lesson | Skills |
|---|---|---|
| Q1 | [M00-01](../01-setup/) | running notebooks |
| Q2-Q4 | [M00-02](../02-python-basics/) | lists, loops, comprehensions, dictionaries |
| Q5-Q6 | [M00-03](../03-functions-modules-errors-files/) | writing a function that checks its input, error types |
| Q7-Q9 | [M00-04](../04-numpy-essentials/) | boolean masks, z-scores, aggregating along an axis |
| Q10-Q15 | [M00-05](../05-pandas-essentials/) | filtering, groupby, sorting with `iloc`, merge |
| Q16-Q17 | [M00-06](../06-plotting/) | a labelled Matplotlib histogram, a coloured Plotly scatter |
| Q18 | [M00-07](../07-git-github/) | the Git workflow |

Write each answer into the variable the question names (`q1`, `q2`, ...), then run **Mark my quiz**. The marker checks **results, not code**, so any correct approach counts. For two questions it inspects the chart you made. It never shows the answers: they are stored scrambled (as hashes), and the worked solutions are in a separate notebook.

## The playground

| Section | What you do |
|---|---|
| Concept quiz | 15 multiple-choice questions on M00, each with instant feedback and the lesson to revisit |
| Your results by lesson | a chart of right, wrong and unanswered questions per lesson |
| What does it print? | 10 flashcards: predict a snippet's output, then reveal it (works without a kernel) |

<details>
<summary><b>Deep dive: how the marker checks answers without revealing them</b></summary>

The marker never stores the answers themselves. For each question it stores a short **hash**: the result of a one-way scrambling function (SHA-256) applied to the answer. Your answer is normalised (numbers rounded to 2 decimals, text lower-cased without spaces), scrambled the same way, and the two scrambles are compared. Equal scrambles mean equal answers, but you can't work backwards from a scramble to the answer.

Websites store passwords the same way: they keep only the hash, never the password. The same idea, with "salted" hashes and much slower functions, protects real systems. For questions that need more than one value (a function, a chart), the marker runs checks instead: it calls your `tip_rate` with test inputs (including a bill of 0, which must raise a `ValueError`), and it reads the bars and labels of your Matplotlib axes. That's how automated tests in software work too: run the code on known inputs and compare with the expected results.

</details>

## Summary

- The recap runs every M00 skill on one dataset, with a link to each full lesson.
- The practical quiz (18 questions) gives a score, a verdict and the lessons to revisit.
- **16 or more out of 18** is the skip-test pass mark for M00.
- The concept quiz and flashcards check understanding and code reading.

## Navigation

← Previous: [M00-07 Git and GitHub for learners](../07-git-github/) · ↑ [M00 Python for Data Science](../) · Next: [M01 Statistics](../../../01-math/01-statistics/) →
