# Hyperparameter tuning

*M07 ML Foundations · Part 3: Machine Learning · Lesson 8 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/08-hyperparameter-tuning/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/08-hyperparameter-tuning/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/08-hyperparameter-tuning/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/08-hyperparameter-tuning/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell **parameters** (learned) from **hyperparameters** (chosen)<br>• read **validation curves** for one hyperparameter at a time<br>• run a **grid search**, by hand and with `GridSearchCV` (pipelines: `step__parameter`)<br>• design a **search space**: log scales, ranges, the edge rule<br>• run a **random search** with `RandomizedSearchCV` and explain why it often beats a grid<br>• run **Bayesian optimisation** with **Optuna** (TPE), including conditional spaces<br>• recognise **overfitting to the validation folds**, and report an honest score |
| **Before you start** | [M07-07 Cross-validation](../07-cross-validation/); [M07-04 Overfitting](../04-overfitting-underfitting-bias-variance/) helps with validation curves |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab. The notebooks install Optuna if it's missing (`%pip install optuna`, a few seconds) |
| **Data** | breast cancer (569 tumours, 30 measurements; bundled with scikit-learn), the 70/30 split of M07-06 |

## The picture

![Heatmap of the accuracy of 36 combinations of C and gamma: a bright diagonal ridge of good settings, best 0.982, and dark corners at 0.628.](images/grid-search.png)

*36 settings tried. The good ones form a ridge: C and gamma have to be tuned together.*

## Why it matters

Most models have settings chosen before training, and they can matter more than the choice of model. On this data an SVM with the wrong C and gamma predicts "benign" for every tumour (62.8%); with good ones, it's right about 98% of the time. Searching for good settings is routine, and it's easy to do badly: wasting the budget in hopeless regions, or believing the best score a search reports, which is always a little lucky.

## Intuition

A search tries settings and compares their cross-validated scores. A **grid** tries every combination of a few values: thorough, but its cost multiplies with every hyperparameter, and it tests only a few distinct values of each. A **random** search spreads a fixed budget over the space and tests many distinct values of every hyperparameter. **Bayesian optimisation** (Optuna) remembers what it has seen and spends the next tries where good scores look likely. Whatever the method, the winner's score is the maximum of many noisy estimates, so it's optimistic. Report a score that the search never saw: nested cross-validation or a test set used once.

## Results from the lesson

A standardised RBF support vector machine, tuned over C and gamma with 5-fold CV on 398 training tumours:

| Topic | Finding |
|---|---|
| defaults | C = 1, gamma = "scale": CV accuracy 0.965 |
| validation curves | too little C or gamma underfits (C = 0.01 predicts "benign" for all: 0.628); too much overfits (gamma ≥ 1: training 1.000, CV 0.628) |
| grid search | 6 × 6 decades: best C = 100, gamma = 0.001, CV 0.982; the next two settings are 1 and 2 tumours behind |
| the score map | a diagonal ridge where C and gamma trade off; 40% of the wider map is at the "always benign" floor; extending the range finds no better score |
| random search | 36 tries, 36 distinct values of each hyperparameter (grid: 6): best 0.985 |
| Optuna | 36 trials, best 0.982; 47% of its tries score above 0.97 (random 19%, grid 14%) |
| test set, used once | every tuned winner scores lower on test than on CV (by 1.7 to 4.3 points); random search's winner scores 0.942, below the defaults' 0.953 |
| near-ties | across 169 settings CV and test agree (correlation 0.98); among the 6 settings with CV ≥ 0.98, the correlation is about 0 |
| bigger budgets | random search with 5, 20, 100 tries: best CV 0.970, 0.979, 0.985; test 0.942, 0.958, 0.961 |
| nested CV | random search's best CV 0.985, nested estimate 0.980 |

## The playground

| Section | What you do |
|---|---|
| The score landscape in 3D | rotate the CV-accuracy surface over C and gamma, with the tries of grid, random and Optuna (works without a kernel) |
| The race | press play: the three searches try by try, side by side, with their best score so far (works without a kernel) |
| Budget lab | slide the number of tries from 4 to 100: the best CV score keeps rising, its test score stops improving (works without a kernel) |
| Quiz: how would you tune it? | seven situations: grid, random, Optuna, extend the range, log scale or nested CV? |

## Exercises

1. A grid by hand: nearest neighbours with k = 1 to 29 (best k = 5, 0.967).
2. `GridSearchCV` over k and the weighting: 60 settings, 300 fits; the "winner" beats k = 5 by 0.00003.
3. Random search over three tree hyperparameters: all 20 depths tried; CV 0.947 vs test 0.865.
4. Optuna with a conditional space (gamma only for the RBF kernel): the linear kernel wins (0.987) and gets 68% of the trials.
5. Detect a best value on the edge of the grid, and widen the range (C = 1 → C = 10).
6. Challenge: nested CV around an Optuna search by hand: 0.982 claimed, 0.975 nested.

## Choosing at a glance

| If... | Use |
|---|---|
| one or two hyperparameters, cheap fits | grid search (and look at the whole map) |
| three or more hyperparameters, cheap fits | random search with a fixed budget |
| expensive fits (minutes or more), or conditional spaces | Optuna (Bayesian optimisation) |
| rates, strengths, scales | log scale: `np.logspace`, `loguniform`, `log=True` |
| the best is on the edge | widen the range in that direction |
| you need to report how good the tuned model is | nested CV, or a test set used once |

<details>
<summary><b>Deep dive: why random search beats a grid, and how TPE chooses the next try</b></summary>

**Random vs grid.** Suppose only one of d hyperparameters really matters (the others barely change the score). A grid with n values per hyperparameter spends n^d tries but tests only n distinct values of the important one. A random search with the same n^d tries tests n^d distinct values. Even with a much smaller budget, random search looks at the important direction in far more places. That's the argument of Bergstra and Bengio (2012), and in practice, with several hyperparameters, some always matter much more than others. Random search also avoids the grid's blind spots between its lines, and its budget is a free choice.

**TPE.** Optuna's default sampler, the Tree-structured Parzen Estimator (Bergstra et al., 2011), splits the tries so far into the best ones (by default the top 10%, at most 25 trials) and the rest. It fits a density to each group: ℓ(x) for the good settings and g(x) for the others (kernel density estimates; in current Optuna, by default one joint density over all the hyperparameters, so it can follow a diagonal ridge like the one in the lesson). It then draws candidates from ℓ and keeps the one with the largest ratio ℓ(x) / g(x): a setting that looks like the good ones and unlike the bad ones. Maximising this ratio is equivalent to maximising the expected improvement over the threshold. The first 10 trials (`n_startup_trials`) are random, to have something to model. In the playground's race, those 10 are exactly random search's first 10, and the difference afterwards is TPE's model at work.

</details>

## Summary

- Hyperparameters are set before training; they control flexibility and regularisation, and they interact.
- Grid search for one or two hyperparameters; random search or Optuna beyond.
- Log scales for rates and strengths; widen the range when the best is on the edge.
- Optuna concentrates its tries in good regions; that matters most when each try is expensive.
- The best score of a search is optimistic, and settings within the fold noise can't be told apart: don't chase the third decimal.
- Report nested CV or a test score used once.

## Data and citation

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B, CC BY 4.0. Bundled with scikit-learn as `load_breast_cancer`.

## Further reading

- scikit-learn, [Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html): grid, random and successive-halving searches.
- Optuna documentation, [Tutorial](https://optuna.readthedocs.io/en/stable/tutorial/index.html): studies, search spaces, pruning, visualisation.
- James Bergstra and Yoshua Bengio (2012), "[Random search for hyper-parameter optimization](https://jmlr.org/papers/v13/bergstra12a.html)", *Journal of Machine Learning Research* 13.
- James Bergstra, Rémi Bardenet, Yoshua Bengio and Balázs Kégl (2011), "Algorithms for hyper-parameter optimization", *NeurIPS 24* (TPE).
- Takuya Akiba, Shotaro Sano, Toshihiko Yanase, Takeru Ohta and Masanori Koyama (2019), "[Optuna: a next-generation hyperparameter optimization framework](https://doi.org/10.1145/3292500.3330701)", *KDD 2019*.

## Navigation

← Previous: [M07-07 Cross-validation](../07-cross-validation/) · ↑ [M07 ML Foundations](../) · Next: [M07-09 Pipelines and reproducibility](../09-pipelines-reproducibility/) →
