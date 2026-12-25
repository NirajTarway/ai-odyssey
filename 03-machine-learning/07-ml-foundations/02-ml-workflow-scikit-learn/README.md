# The ML workflow and the scikit-learn API

*M07 ML Foundations · Part 3: Machine Learning · Lesson 2 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • follow the **ML workflow** from question to prediction<br>• use the shared scikit-learn methods: **`fit`, `predict`, `predict_proba`, `transform`, `score`**<br>• tell **estimators**, **predictors** and **transformers** apart, and write simple ones yourself<br>• build a first end-to-end model in a **pipeline** and compare it with a **baseline**<br>• read what a fitted model has learned |
| **Before you start** | [M07-01 What is machine learning?](../01-what-is-ml/) and the pipeline idea from [M06-04](../../../02-data-science/06-feature-engineering/04-scaling-and-data-leakage/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Palmer Penguins (342 penguins with measurements, 3 species; CC0), loaded from seaborn's copy, then the original CSV, then a simulated stand-in offline; breast cancer (bundled with scikit-learn) for the challenge |

## The picture

![3D scatter plot of 86 test penguins in three species, with a red ring around the single one that the model got wrong.](images/one-mistake.png)

*The whole workflow, from loading to checking: 86 penguins that the model had never seen, and one mistake.*

## Why it matters

scikit-learn has hundreds of models, and they all work the same way: create, `fit`, `predict`, `score`. Data preparation steps follow the same pattern with `fit` and `transform`, and pipelines chain them together. Once these few methods and the workflow around them are familiar, trying a new model is a one-line change, and the most common beginner mistakes (preparing with test data, forgetting a baseline, judging a model on its own training data) become easy to avoid.

## Intuition

An **estimator** is anything that learns from data with `fit`. A **predictor** (classifier or regressor) then answers questions about new rows with `predict`. A **transformer** changes data with `transform`, using what it learned from the training data. Everything learned is stored on the object in attributes ending with `_`; everything you choose is set when you create it. A **pipeline** is a chain of transformers ending in a predictor, which behaves like a single estimator.

## Results from the lesson

| Topic | Finding |
|---|---|
| estimator from scratch | a 15-line nearest-centroid classifier gives exactly scikit-learn's predictions: 59.3% on the test penguins |
| why so poor | body mass has a standard deviation of about 774 g, the other measurements 2 to 14 mm: distances are almost all mass |
| transformer from scratch | a standard scaler matches scikit-learn's; test columns end up close to, but not exactly at, mean 0, as they should |
| scaling | nearest centroid 59.3% → 96.5%; 5 nearest neighbours 86.0% → 98.8% |
| first end-to-end model | scaled logistic regression: 85 of 86 test penguins right (98.8%); a borderline penguin gets 0.50 Adelie vs 0.46 Chinstrap |
| baseline | always "Adelie": 44.2% |
| regression, same API | body mass from bill and flipper: about 50 g per mm of flipper; test R² 0.69 |

## The playground

| Section | What you do |
|---|---|
| Penguins in 3D | rotate the penguins and switch which three measurements are shown (works without a kernel) |
| Model lab | pick two measurements, a model and scaling; see the model's areas and its test accuracy |
| Nearest neighbours: choose k | slide `k` from 1 to 200 and watch the areas smooth out (works without a kernel) |
| What if some labels are wrong? | corrupt part of the training labels and compare how the models cope |
| How sure is the model? | set a penguin's measurements and read `predict_proba` |
| You vs the model | guess species from measurements for ten test penguins and compare scores |

## Exercises

1. Fit, predict and score a scaled 3-nearest-neighbours pipeline.
2. Write a most-frequent baseline from scratch and match `DummyClassifier`.
3. Write a min-max scaler from scratch and see why test values can fall outside 0 to 1.
4. Compare five models in one loop against the baseline.
5. Predict flipper length with the same API, against `DummyRegressor`.
6. Challenge: run the whole workflow on the breast cancer data and reach 95% test accuracy.

## The API in one table

| Method | Who has it | What it does |
|---|---|---|
| `Model(hyperparameters)` | every estimator | create it, with its settings |
| `fit(X, y)` | every estimator | learn from the training data; returns the estimator |
| `predict(X)` | classifiers, regressors | one answer per row |
| `predict_proba(X)` | most classifiers | one probability per class per row |
| `score(X, y)` | classifiers (accuracy), regressors (R²) | one number: how good |
| `transform(X)` | transformers | the changed data |
| `fit_transform(X)` | transformers | fit and transform the same data (training data only) |
| `get_params()`, `set_params()` | every estimator | read or change hyperparameters |

<details>
<summary><b>Deep dive: why scikit-learn is designed this way</b></summary>

The library's design paper (Buitinck et al., 2013) names a few principles. **Consistency**: all objects share a small interface (`fit`, `predict`, `transform`), so code written for one model works for all. **Inspection**: hyperparameters and learned values are plain public attributes, and the trailing underscore marks what came from data. **Non-proliferation of classes**: data are NumPy arrays or DataFrames, not special dataset objects, and hyperparameters are plain Python values. **Composition**: pipelines (and the `ColumnTransformer` of M07-09) build complex models out of simple steps. **Sensible defaults**: every hyperparameter has a reasonable default, so `LogisticRegression()` works out of the box. One more convention makes model selection possible: `__init__` only stores the hyperparameters and never touches data, so `clone` can make a fresh, unfitted copy of any estimator, and tools like `cross_val_score` and `GridSearchCV` (M07-07, M07-08) can refit the same model many times on different data. Your own classes in this lesson follow the same rules, which is why they could be dropped into a pipeline.

</details>

## Summary

- The workflow: question, data, **split**, prepare, train (with a **baseline**), evaluate on unseen data, use, and loop back.
- **Estimators** `fit`; **predictors** add `predict`/`score`; **transformers** add `transform`. Learned values end with `_`.
- Fit preparation steps on the **training data only**; a **pipeline** does this for you.
- The shared API makes comparing models a loop. Always include a `DummyClassifier` or `DummyRegressor`.
- `score` means accuracy for classifiers and R² for regressors.

## Data and citation

- Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). *PLoS ONE*, 9(3), e90081. Data via the [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) package (Horst, Hill and Gorman), CC0.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; bundled with scikit-learn as `load_breast_cancer`.

## Further reading

- scikit-learn, [Getting started](https://scikit-learn.org/stable/getting_started.html): fitting and predicting, transformers, pipelines and model evaluation in one page.
- scikit-learn, [Glossary of common terms and API elements](https://scikit-learn.org/stable/glossary.html): the exact meaning of estimator, transformer, `fit`, `predict` and friends.
- Lars Buitinck et al. (2013), "[API design for machine learning software: experiences from the scikit-learn project](https://arxiv.org/abs/1309.0238)", the design ideas behind the shared interface.
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*, chapter 2 (an end-to-end project); its [notebooks](https://github.com/ageron/handson-ml3) are free.

## Navigation

← Previous: [M07-01 What is machine learning?](../01-what-is-ml/) · ↑ [M07 ML Foundations](../) · Next: [M07-03 Train, validation and test splits](../03-train-validation-test-splits/) →
