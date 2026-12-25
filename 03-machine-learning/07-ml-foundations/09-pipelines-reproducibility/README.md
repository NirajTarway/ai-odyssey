# Pipelines and reproducibility

*M07 ML Foundations · Part 3: Machine Learning · Lesson 9 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/09-pipelines-reproducibility/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/09-pipelines-reproducibility/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/09-pipelines-reproducibility/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/09-pipelines-reproducibility/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see why **hand-made preprocessing** breaks on new data<br>• build a **`ColumnTransformer`** (different steps for numbers and categories) inside a **`Pipeline`**<br>• cross-validate and tune the **whole pipeline**, so nothing leaks between folds<br>• spot **leaks**: columns that won't be known at prediction time<br>• make results **repeatable**: one seed, recorded versions, `requirements.txt`<br>• **save and reload** a model with `joblib`, with a record of how it was made, and predict from a file |
| **Before you start** | [M07-08 Hyperparameter tuning](../08-hyperparameter-tuning/); [M06-01 Encoding](../../../02-data-science/06-feature-engineering/01-encoding-categorical-variables/) and [M06-04 Scaling and data leakage](../../../02-data-science/06-feature-engineering/04-scaling-and-data-leakage/) help |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the Titanic passenger list (891 passengers, 15 columns; seaborn's copy), downloaded once into a small project folder `titanic_project/`. Without internet, a simulated stand-in with the same columns, and the notebooks say so |

## The picture

![Bar chart of five accuracies on the Titanic: an honest pipeline gives 0.810; adding the column "alive" gives a perfect 1.000.](images/which-score-to-trust.png)

*Five ways to get a score. The most impressive one is a cheat: the column "alive" is the answer.*

## Why it matters

A model is more than its last line. Missing values are filled, categories are encoded, numbers are scaled, and every one of those steps learns something from the training data. Done by hand, they are easy to get subtly wrong: fitted on the test data too, forgotten when new data arrives, or applied in a different order. And a result nobody can repeat (not even you, a month later) can't be trusted. Pipelines, seeds and saved records turn a notebook experiment into something you can rerun, hand over and use.

## Intuition

A **pipeline** is a recipe that is learned as one piece: `fit` learns the medians, the categories, the scales and the model together from the training data; `predict` applies exactly the same steps to anything new. Cross-validating or tuning the pipeline repeats the whole recipe inside each fold, so the validation data never shapes the preprocessing. **Reproducibility** means writing down every choice that could change the result (the data file, the seed, the library versions, the settings) so that running it again gives the same numbers. **Saving** the fitted pipeline, with that record next to it, is how a model leaves the notebook.

## Results from the lesson

Survival on the Titanic from 7 columns (age, sibsp, parch, fare, pclass, sex, embarked); 668 training and 223 test passengers (stratified, seed 0):

| Topic | Finding |
|---|---|
| the raw file | 891 rows, 15 columns; age missing for 177 (136 in training), embarked for 2, deck for 688; `alive` is a copy of the target |
| by hand | median 29 and `get_dummies`, then scaling: test accuracy 0.789; three new passengers give `embarked_X` instead of `embarked_S`, and `predict` raises "The feature names should match those that were passed during fit." |
| the pipeline | `ColumnTransformer` + logistic regression: test accuracy 0.789; always 12 columns, whatever comes in; the unknown port "X" is ignored, the missing age becomes 29 |
| cross-validation | 5-fold accuracy 0.810 ± 0.016; with the leaky `alive` column, 1.000 |
| tuning the pipeline | one `GridSearchCV` over 3 models and the imputer: histogram gradient boosting with learning rate 0.03 wins (CV 0.825); test accuracy 0.803 |
| seeds | without `random_state` a random forest scores about 0.78 to 0.81 from run to run; with seed 0, 0.812 every time |
| saving | the tuned pipeline is about 309 kB with `joblib`; reloaded, it gives exactly the same predictions; the project folder holds the data, the model, its JSON record and `predictions.csv` |

## The playground

| Section | What you do |
|---|---|
| Pipeline X-ray | pick a passenger: see how each column, after preprocessing, pushes the prediction (works without a kernel) |
| Build a passenger | set class, sex, age (or unknown), fare and port (even a typo) and watch the prediction |
| Reproducibility lab | a 10 × 10 map of test accuracy over split seeds and model seeds: the split matters far more (works without a kernel) |
| Leakage lab | five ways to get a score, from honest to a perfect 1.000 with a leaked column (works without a kernel) |
| Quiz: what would you do? | seven project situations: drop the column, ignore unknowns, use a pipeline, set a seed, record versions or retrain? |

## Exercises

1. More columns in the `ColumnTransformer` (`who`, `alone`): 17 columns, CV 0.810 → 0.823.
2. Find the leak among seven extra columns: `alive` scores 1.000.
3. Unknown categories: `handle_unknown="error"` refuses, `"ignore"` guesses, cleaning the data is best.
4. Seeds: five unseeded forests give several different scores, five seeded ones exactly one.
5. Save, record and reload a model, and prove the copy is identical.
6. Challenge: a whole project in two functions, `train_and_save` and `predict_file`, reproducible to the last digit.

## Choosing at a glance

| If... | Use |
|---|---|
| numbers and categories need different steps | `ColumnTransformer` inside a `Pipeline` |
| new data may have categories never seen | `OneHotEncoder(handle_unknown="ignore")`, and log the unknown values |
| you cross-validate or tune | pass the whole pipeline, never pre-processed data |
| a column is suspiciously good | ask: will it be known when we predict? |
| anything is random (splits, folds, forests, boosting) | one `SEED` constant, passed everywhere |
| someone else must rerun it | `requirements.txt` with pinned versions, and the data file in the project |
| you save a model | `joblib.dump` plus a JSON record (versions, features, scores); load only files you trust |

<details>
<summary><b>Deep dive: what exactly gets saved, and why versions matter</b></summary>

`joblib.dump` pickles the fitted pipeline: every learned attribute (the imputer's medians, the encoder's categories, the scaler's means and scales, the model's coefficients or trees) plus references to the classes that use them. Loading rebuilds the objects by importing those classes from the scikit-learn you have installed. If that version differs from the one that saved the file, the class's code may have changed; scikit-learn warns with `InconsistentVersionWarning`, and the model may behave differently or fail. That's why the record stores the versions: the safe fix is to recreate the original environment (or retrain).

Pickle files are also programs: loading one can run arbitrary code. Share them only with people who trust you, and load only files you made or trust. The [skops](https://skops.readthedocs.io/) format stores scikit-learn models in a way that can be inspected before loading. For serving models outside Python, formats such as ONNX exist.

Full determinism has limits too: some libraries give slightly different results on different hardware or with different numbers of threads. A seed makes a run repeatable on the same setup; the record tells you what the setup was.

</details>

## Summary

- Put every step that learns from data inside a `Pipeline`; use a `ColumnTransformer` for different column types.
- Cross-validate and tune the whole pipeline; any step fitted outside it can leak.
- Before using a column, ask whether it will be known at prediction time.
- One seed for every random choice; record the data, the versions and the settings.
- Save the fitted pipeline with `joblib` and a record next to it; reloaded, it predicts identically; load only files you trust.
- M07 is complete: you can now train, evaluate, tune and ship a model honestly. M08 opens the toolbox of supervised models.

## Data and citation

- Titanic passenger list: seaborn's copy (`seaborn-data/titanic.csv`) of the widely used teaching dataset (originally compiled from passenger records such as [Encyclopedia Titanica](https://www.encyclopedia-titanica.org/)).

## Further reading

- scikit-learn, [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html): `Pipeline`, `ColumnTransformer`, `make_column_selector`.
- scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html): leakage and controlling randomness.
- scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html): joblib, pickle, skops and ONNX, with their security trade-offs.
- Sayash Kapoor and Arvind Narayanan (2023), "[Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804)", *Patterns* 4(9).

## Navigation

← Previous: [M07-08 Hyperparameter tuning](../08-hyperparameter-tuning/) · ↑ [M07 ML Foundations](../) · Next: [M08-01 Linear regression](../../08-supervised/01-linear-regression/) →
