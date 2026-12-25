# Python basics

*M00 Python for Data Science · Part 0: Foundations · Lesson 2 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/02-python-basics/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/02-python-basics/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/02-python-basics/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/02-python-basics/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • work with **numbers, strings and booleans**<br>• keep values together in **lists, tuples, dictionaries and sets**<br>• make decisions with **if / elif / else**<br>• repeat work with **for and while loops**<br>• write loops in one line with **comprehensions** |
| **Before you start** | [M00-01 Setting up your environment](../01-setup/): you can open a notebook and run a cell |
| **Time** | about 60 minutes for the lesson, 45 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | ten students' test scores and study hours, typed in by hand |

## The picture

![Bar chart of ten students' test scores with the class average, 77.5, as a dashed line. Nine bars are green; one, Eli's, is red, below 60.](images/test-scores.png)

*Lists, loops, conditions and a function, put together: the colour of each bar is decided by an `if`.*

## Why it matters

Every later lesson, from averages to neural networks, is built from the same few pieces: values stored in variables, collections of values, decisions and loops. pandas and NumPy (Lessons 4 and 5) do these things faster and in fewer lines, but they make sense only once you know what they're doing for you.

## Intuition

Think of a program as a recipe. **Variables** are labelled bowls; **lists** are a row of bowls in order; a **dictionary** is a spice rack where you find things by their label; an **if** is "if the batter is too thick, add milk"; a **loop** is "for each egg: crack it into the bowl". Most data code is just these steps, repeated over many rows.

## Definitions

| Term | Meaning | Example |
|---|---|---|
| variable | a name that refers to a value | `score = 83` |
| `int`, `float` | whole numbers; numbers with a decimal point | `78`, `77.5` |
| `str` | text | `"Fatima"`, `f"{name} scored {score}"` |
| `bool` | `True` or `False` | `score >= 60` |
| list | an ordered, changeable collection | `scores[2:5]`, `scores.append(81)` |
| tuple | an ordered collection that can't change | `name, score = ("Ana", 78)` |
| dict | key → value lookups | `score_of["Fatima"]` |
| set | unique values, no order | `chess & coding` |
| index, slice | a position (from 0); a range of positions that stops *before* its end | `scores[0]`, `scores[2:5]` |
| comprehension | a loop that builds a list, dict or set in one line | `[s + 5 for s in scores]` |

## Results from the lesson

| Question | Answer |
|---|---|
| class average | **77.5** (775 points / 10 students), from 54 to 95 |
| `scores[2:5]` | `[65, 88, 54]`: positions 2, 3, 4 |
| grades (A 90+, B 80+, C 70+, D 60+) | 2 A, 3 B, 2 C, 2 D, 1 F |
| best students needed for 350 points (a `while` loop) | 4 (95 + 92 + 89 + 88 = 364) |
| scored 85 or more | Ben, Dina, Fatima, Jo |
| most points per hour | Eli (27.0), who has the *lowest* score: a ratio can rank very differently from what you care about |
| `0.1 + 0.2` | `0.30000000000000004`: round when printing, never compare decimals with `==` |

## The playground

| Section | What you do |
|---|---|
| Mini quiz | 10 questions with instant feedback and a running score |
| Slicing explorer | sliders for start, stop and step highlight what a slice takes |
| if / else: the pass mark | a slider moves the pass mark; 9 of 10 pass at 60, 5 at 80 (works without a kernel) |
| A for loop, step by step | a slider steps through a running total, from 78 to 775 (works without a kernel) |
| Comprehension builder | choose an expression and a condition and see the one-line loop run |

<details>
<summary><b>Deep dive: why counting starts at 0 and slices stop early</b></summary>

An index is an **offset**: how many items to skip from the start. The first item is 0 items from the start, so it's `scores[0]`. Slices use **half-open** ranges, `[start, stop)`, which make the arithmetic tidy:

- `scores[a:b]` has exactly `b - a` items.
- `scores[:k] + scores[k:]` is the whole list, with no overlap and no gap, for any `k`.
- `range(len(scores))` gives exactly the valid indices, 0 to 9.

The cost is the classic **off-by-one** mistake: reaching for `scores[10]` in a list of 10 (an `IndexError`), or running a loop one time too many. When in doubt, print the slice or the loop counter.

</details>

## Summary

- `/` always gives a float; `//` and `%` give the whole-number part and the remainder. Round decimals when printing.
- f-strings (`f"{x:.2f}"`) are the easiest way to mix text and numbers.
- `==` compares, `=` stores.
- Lists count from 0 and slices stop before their end. Copy a list with `.copy()` before changing it.
- Dictionaries look things up by key; `.get(key, default)` avoids a `KeyError`. Sets keep unique values and compare groups.
- `if / elif` runs only the first true branch, so the order of the conditions matters.
- A `for` loop visits each item; an accumulator builds a result step by step. A `while` loop needs a condition that eventually turns false.
- Comprehensions are one-line loops: `[expression for item in collection if condition]`.

## Further reading

- [The Python Tutorial](https://docs.python.org/3/tutorial/), sections 3-5 (informal introduction, control flow, data structures).
- [Python documentation: built-in types](https://docs.python.org/3/library/stdtypes.html).
- [Floating-point arithmetic: issues and limitations](https://docs.python.org/3/tutorial/floatingpoint.html).

## Navigation

← Previous: [M00-01 Setting up your environment](../01-setup/) · ↑ [M00 Python for Data Science](../) · Next: [M00-03 Functions, modules, errors and files](../03-functions-modules-errors-files/) →
