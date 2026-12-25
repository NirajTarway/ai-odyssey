# Functions, modules, errors and files

*M00 Python for Data Science · Part 0: Foundations · Lesson 3 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/03-functions-modules-errors-files/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/03-functions-modules-errors-files/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/03-functions-modules-errors-files/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/03-functions-modules-errors-files/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write **functions** with default and keyword arguments, and return results<br>• **import** modules (`math`, `statistics`, `datetime`, `csv`, `pathlib`) and make your own<br>• handle **errors** with `try` / `except`, and `raise` your own<br>• read and write **text and CSV files**, including messy ones |
| **Before you start** | [M00-02 Python basics](../02-python-basics/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab; the download needs internet (a built-in copy is used without it) |
| **Data** | daily weather for London, January 2024: highest and lowest temperature and rainfall, from [Open-Meteo](https://open-meteo.com/)'s historical archive (model-based ERA5 estimates; CC BY 4.0) |

## The picture

![London in January 2024: daily high and low temperatures, with a cold snap mid-month, above a bar chart of rain that peaks at 30 mm on day 4.](images/one-month-of-weather.png)

*A month of real weather, read from a file with functions you write yourself.*

## Why it matters

Data lives in files, and files are imperfect: extra header lines, missing values, a comma where a decimal point should be. To analyse data you need to read it, check it, and keep going when one row is broken, and you need to package that work into functions you can reuse. Every later lesson relies on these skills, even when pandas does the reading for you.

## Intuition

A **function** is a recipe card: give it ingredients (arguments), get a dish back (`return`). A **module** is a recipe book someone else wrote; `import` opens it. An **exception** is the kitchen shouting "we're out of eggs!": you can plan for it (`try` / `except`) instead of the whole dinner stopping. A **file** is the pantry: open it, take out what you need, close it (`with` does the closing for you).

## Definitions

| Term | Meaning | Example |
|---|---|---|
| function, parameter, argument | a named block of reusable code; the placeholder it receives; the value you pass in | `def convert(celsius, to="F")`, `convert(-5.2)` |
| default / keyword argument | a value used when the caller leaves one out; an argument passed by name | `to="F"`; `convert(-5.2, to="K")` |
| `return` | sends a result back to the caller (without it you get `None`) | `return celsius + 273.15` |
| module, standard library | a file of code you can import; the modules that come with Python | `import math`, `from datetime import date` |
| exception | an error with a type and a message | `ValueError: could not convert string to float: 'n/a'` |
| `try` / `except` / `raise` | run code that may fail; handle a specific error; signal one yourself | `except ValueError:`; `raise ValueError("unknown unit")` |
| `Path` | a file or folder location that works on every operating system | `Path("weather_data") / "notes.txt"` |
| CSV | a text table: one row per line, values separated by commas | `2024-01-18,2.5,-5.2,0.00` |

## Results from the lesson

| Question | Answer |
|---|---|
| average high / low | **7.9 °C / 1.9 °C** |
| warmest day / coldest night | **23 January, 13.0 °C / 18 January (a Thursday), −5.2 °C** |
| wettest day; total rain | **4 January, 30.3 mm**; **67.5 mm** in the month, with 10 days of at least 1 mm |
| nights below freezing | **8**, six of them in the cold snap of 15-20 January |
| the file's layout | 2 lines of location details, a blank line, then the table's header on line 4 |
| a messy copy with 4 broken lines | the simple reader stops at the first bad value; the safe reader keeps all 31 days and reports 3 bad lines with their numbers |

## The playground

| Section | What you do |
|---|---|
| A function's arguments | change `convert`'s arguments with sliders and see the exact call and its result |
| The month in any unit | switch the whole month between °C, °F and K (works without a kernel) |
| Error explorer | type any text and see what `float()` makes of it (`"nan"` and `"1e3"` are surprises) |
| Break the file | add broken lines to a CSV and watch two readers cope, with and without a column check |
| A month on a calendar | highs, lows or rain laid out by week and weekday (works without a kernel) |

<details>
<summary><b>Deep dive: why catching every error is a bad idea</b></summary>

It's tempting to wrap code in `try: ... except: pass` so it never stops. But an exception is information. A bare `except:` catches *everything*, including a typo in a variable name (`NameError`), a bug in your logic (`TypeError`), even the user pressing Stop (`KeyboardInterrupt`), and turns all of them into silence. The program carries on with wrong or missing data, and the problem surfaces much later, far from its cause.

The rules of thumb:

1. **Catch the specific exceptions you expect** (`ValueError` for bad numbers, `FileNotFoundError` for a missing file), where you know how to handle them.
2. **Handle them visibly:** record which row failed and why, as `read_weather_safely` does, instead of dropping it quietly.
3. **Check for problems that don't raise exceptions.** The decimal-comma row `2024-02-03,8.0,2.5,1,2` reads without any error as 1 mm of rain instead of 1.2, unless you check that each row has 4 values.
4. **Raise early, with a clear message,** when your own function gets an input it can't handle.

</details>

## Summary

- Write **functions** for anything you do more than once. Return results; give optional settings default values; name arguments when it makes calls clearer.
- Python's **standard library** covers maths, statistics, dates, files, CSV and downloads; `import` it, and make your own modules from `.py` files.
- **Exceptions** are information: catch the ones you expect, report problems, and `raise` your own with clear messages.
- Use **`Path`** for locations and **`with open(...)`** for reading and writing. **Look at a file before parsing it**, and check that each row has the shape you expect.

## Further reading

- [The Python Tutorial: defining functions](https://docs.python.org/3/tutorial/controlflow.html#defining-functions), [modules](https://docs.python.org/3/tutorial/modules.html), [errors and exceptions](https://docs.python.org/3/tutorial/errors.html), [reading and writing files](https://docs.python.org/3/tutorial/inputoutput.html#reading-and-writing-files).
- [`pathlib`](https://docs.python.org/3/library/pathlib.html) and [`csv`](https://docs.python.org/3/library/csv.html) in the Python documentation.
- [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (the data source; free for non-commercial use, CC BY 4.0).

## Navigation

← Previous: [M00-02 Python basics](../02-python-basics/) · ↑ [M00 Python for Data Science](../) · Next: [M00-04 NumPy essentials](../04-numpy-essentials/) →
