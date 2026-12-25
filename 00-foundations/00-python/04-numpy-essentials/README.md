# NumPy essentials

*M00 Python for Data Science · Part 0: Foundations · Lesson 4 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/04-numpy-essentials/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/04-numpy-essentials/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/04-numpy-essentials/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/04-numpy-essentials/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • create NumPy **arrays** and read their **shape**<br>• select data with **indexing, slicing and boolean masks**<br>• replace loops with **vectorised** code (and time the difference)<br>• combine shapes with **broadcasting**<br>• **aggregate** along an axis, and make **reproducible random numbers** |
| **Before you start** | [M00-03 Functions, modules, errors and files](../03-functions-modules-errors-files/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Palmer Penguins: bill length and depth, flipper length and body mass of 342 penguins of 3 species (Gorman, Williams and Fraser, 2014; CC0), as NumPy arrays |

## The picture

![Scatter plot of penguin flipper length and body mass, coloured by species. Only Gentoo penguins lie above a dashed line at 5,000 g.](images/boolean-masks.png)

*One condition, such as `mass > 5000`, picks rows out of a whole array at once: no loop needed.*

## Why it matters

Python lists handle numbers one at a time. NumPy handles whole arrays at once, in fast compiled code: shorter programs, and often a hundred times faster. pandas tables, scikit-learn models and PyTorch tensors are all built on the same array ideas, so the shapes, masks, axes and broadcasting rules you learn here come back in every later lesson.

## Intuition

An array is a spreadsheet block with strict rules: every cell holds the same type of number, and the block has a fixed **shape**. Instead of telling the computer "for each cell, do this", you say "do this to the block". **Masks** are a column of ticks and crosses that pick rows. **Broadcasting** is NumPy's way of saying "you gave me one row of averages; I'll pretend it's written on every row".

## Definitions

| Term | Meaning | Example |
|---|---|---|
| array, dtype | a grid of values of one type | `np.array([3750.0, 3800.0])`, `float64` |
| shape, axis | the size along each dimension; one dimension | `(342, 4)`: axis 0 has 342 rows, axis 1 has 4 columns |
| slice | a range of positions along an axis | `measurements[:3, 2]` |
| boolean mask | an array of True/False used to select elements | `mass > 5000` |
| vectorised | working on whole arrays instead of looping over elements | `masses / 1000` |
| broadcasting | stretching dimensions of size 1 (or missing ones) so shapes match | `(342, 4) - (4,)` |
| aggregation | reducing values to fewer, along an axis | `measurements.mean(axis=0)` |
| seed | the starting point of a random number generator | `np.random.default_rng(42)` |

## Results from the lesson

| Question | Answer |
|---|---|
| shape of the data | **(342, 4)**: 342 penguins × 4 measurements |
| penguins over 5 kg | **61, all of them Gentoos** |
| average mass, Gentoo vs the others | **5,076 g vs 3,711 g** |
| the average penguin | 43.9 mm bill, 200.9 mm flippers, 4,202 g (from 2,700 to 6,300 g) |
| loop vs vectorised, one million numbers | the vectorised version was about 40-70 times faster when tested |
| broadcasting `(342, 4) - (342,)` | an error; `x[:, np.newaxis]`, shape (342, 1), fixes it |
| a random sample of 10 (seed 42) | averages 4,380 g, vs 4,202 g for all 342 |

## The playground

| Section | What you do |
|---|---|
| Broadcasting visualiser | pick two shapes and see the stretched cells drawn as grids, or which dimensions clash |
| A boolean mask | slide a weight threshold and see which penguins `mass > threshold` keeps (works without a kernel) |
| Slicing a table | choose rows and columns and see the slice outlined, with its shape |
| Penguins in 3D | rotate the data and switch between raw units and z-scores (works without a kernel) |
| Seeds and samples | draw random samples and see that the same seed repeats them |

<details>
<summary><b>Deep dive: why NumPy is fast</b></summary>

A Python list stores *pointers* to separate Python objects scattered around memory; each `+` in a loop has to look up each object's type, unpack it, add, and build a new object. A NumPy array stores raw numbers of one type **side by side** in one block of memory. An operation like `masses / 1000` runs a single loop written in C over that block, with no per-element type checks, and modern processors can even handle several numbers per instruction (SIMD).

Broadcasting adds a second trick: a stretched dimension is not copied. NumPy walks through the same memory again with a "stride" of 0, so `measurements - column_means` never builds a (342, 4) table of means.

The cost: arrays have a fixed type and size. Appending an element creates a whole new array, so build Python lists first and convert once, or pre-allocate with `np.zeros`.

</details>

## Summary

- Arrays hold one type of value and have a shape; arithmetic applies to every element.
- Index with `[row, column]`, slice with `:`, filter with boolean masks combined with `&`, the pipe (or) and `~`.
- Vectorised code is shorter and much faster than loops over elements.
- Broadcasting lines shapes up from the right; a dimension fits if it's equal or 1.
- `axis=0` gives one result per column, `axis=1` one per row.
- `np.random.default_rng(seed)` makes random results reproducible.

## Further reading

- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html).
- [NumPy user guide: broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) and [indexing](https://numpy.org/doc/stable/user/basics.indexing.html).
- [Random sampling with `Generator`](https://numpy.org/doc/stable/reference/random/generator.html).
- Data: [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (Horst, Hill and Gorman).

## Navigation

← Previous: [M00-03 Functions, modules, errors and files](../03-functions-modules-errors-files/) · ↑ [M00 Python for Data Science](../) · Next: [M00-05 pandas essentials](../05-pandas-essentials/) →
