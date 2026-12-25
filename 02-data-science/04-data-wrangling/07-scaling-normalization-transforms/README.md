# Scaling, normalization and transforms

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 7 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/07-scaling-normalization-transforms/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/07-scaling-normalization-transforms/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/07-scaling-normalization-transforms/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/07-scaling-normalization-transforms/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see why columns in different units break distance-based methods<br>• use **min-max**, **standard** and **robust** scaling, and know how each handles outliers<br>• tell **scaling** (same shape) from **transforming** (new shape): log, **Box-Cox**, **Yeo-Johnson**, quantile<br>• fit on the training data only, and undo a transform<br>• know which models need scaling and which don't |
| **Before you start** | [M04-05 Outliers](../05-detecting-handling-outliers/), [M01-04 Skewness](../../../01-math/01-statistics/04-skewness/) and [M02-02 Distances](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) (20,640 block groups, 1990 US census; Pace and Barry, 1997) via scikit-learn. Without internet, a simulated stand-in replaces it, and the notebooks say so. |

## The picture

![Five histograms of the same column: raw with skewness 4.94, log −1.04, Box-Cox 0.11, Yeo-Johnson 0.11 and quantile −0.05.](images/five-shapes.png)

*One badly skewed column, five versions. Which one a model should see depends on the model.*

## Why it matters

Population runs into the tens of thousands; median income is a number between 0.5 and 15. Measure the distance between two districts and population takes 99.99% of it. A k-nearest-neighbours model built on those distances explains 15% of the variation in house values; after one line of scaling, about 70%. Other models (trees) don't care at all. Knowing which is which, and which scaler to use, is everyday data preparation.

## Intuition

**Scaling** changes the units, like Celsius to Fahrenheit: the shape of the distribution stays the same, and so does its skewness. **Transforming** bends the number line (log, square root, Box-Cox), which changes the shape: long tails are pulled in. Scalers and transforms both learn numbers from data, so they are fitted on the training data and applied, unchanged, to everything else.

## The tools

| Tool | Formula or idea | Use it when |
|---|---|---|
| `MinMaxScaler` | (x − min) / (max − min), result 0 to 1 | the range is bounded and there are no extreme outliers |
| `StandardScaler` | (x − mean) / SD | the default for most models |
| `RobustScaler` | (x − median) / IQR | there are outliers you want to keep |
| `np.log1p` | log(1 + x) | money, counts, sizes; easy to explain |
| Box-Cox | (x^λ − 1) / λ, λ fitted | positive data; let the data choose the strength |
| Yeo-Johnson | Box-Cox for any value | zeros or negatives |
| `QuantileTransformer` | ranks mapped to a normal | any shape, when distances between values don't matter |

## Results from the lesson

| Question | Answer |
|---|---|
| k-NN R² (test data) | **0.15** unscaled; **0.69-0.70** with min-max, standard or robust scaling |
| decision tree / linear regression | **0.68** / **0.59** with or without scaling |
| `AveOccup` after min-max | 99% of districts squeezed into 0 to 0.004 by one extreme value |
| `Population` skewness | raw **4.9**; log1p **−1.0** (overcorrects); Box-Cox and Yeo-Johnson (λ ≈ 0.24) **0.1** |
| linear coefficients per SD | latitude, longitude and income strongest; population negligible |

## The playground

| Section | What you do |
|---|---|
| Scaler explorer | any column, any of six methods: histograms and statistics before and after |
| Every method, every column | six versions of a column side by side (works without a kernel) |
| Scaling in 3D | rotate income, age and population before and after scaling; watch a district's 20 nearest neighbours change (works without a kernel) |
| The Box-Cox λ slider | slide λ from −1 to 1.5 and watch the skewness (works without a kernel) |
| Which models care? | test R² of k-NN (choose k), a tree and linear regression under every scaling |

<details>
<summary><b>Deep dive: how Box-Cox chooses λ</b></summary>

For each candidate λ, Box-Cox transforms the data and asks how likely the result would be if it came from a normal distribution, allowing for the fact that the transform itself stretches some regions and squeezes others (the log-Jacobian term, (λ − 1) · Σ log x). It picks the λ with the highest likelihood. That's why the chosen λ makes the result close to normal, but not necessarily to a skewness of exactly zero: it balances the whole shape, tails included.

Familiar values of λ: 1 leaves the shape alone, 0.5 is (roughly) the square root, 0 the log, −1 the reciprocal. Yeo-Johnson uses the same family on x + 1 for positive values and a mirrored version for negative ones, so its λ for the same data can differ from Box-Cox's.

</details>

## Summary

- Different units distort distances: the largest-unit column dominates.
- Scalers change units, not shape: min-max (outliers squash it), standard, robust (median and IQR).
- Transforms change shape: log1p, Box-Cox (positive), Yeo-Johnson (any), quantile; `inverse_transform` undoes them.
- Fit on the training data only; use pipelines.
- Scale for distance-, gradient- and penalty-based models and PCA; trees don't need it.

## Further reading

- scikit-learn user guide: [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html) and the example [Compare the effect of different scalers on data with outliers](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html).
- G. E. P. Box and D. R. Cox, "An analysis of transformations", *Journal of the Royal Statistical Society, Series B* (1964).
- I.-K. Yeo and R. A. Johnson, "A new family of power transformations to improve normality or symmetry", *Biometrika* (2000).

## Navigation

← Previous: [M04-06 Fixing types, duplicates, strings and dates](../06-types-duplicates-strings-dates/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-08 Tidy data and reshaping](../08-tidy-data-reshaping/) →
