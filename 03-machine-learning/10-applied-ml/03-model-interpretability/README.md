# Model Interpretability

*M10 Applied ML & Ethics · Part 3: Machine Learning · Lesson 3 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/03-model-interpretability/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/03-model-interpretability/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/03-model-interpretability/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/03-model-interpretability/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell **global** from **local** explanations<br>• measure which features a model needs: **permutation importance**<br>• see what it does with them: **partial dependence** and **ICE** curves<br>• explain one prediction with **SHAP values**, computed from scratch and with the library<br>• use explanations to find leaks, and know what they can't tell you |
| **Before you start** | [M08-09 boosting](../../08-supervised/09-gradient-boosting-xgboost-lightgbm/), [M08-01 linear regression](../../08-supervised/01-linear-regression/) |
| **Time** | about 65 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in less than 1 minute) |
| **Data** | California Housing: 20,640 districts, census of 1990. Without internet, simulated districts replace them, and the notebooks say so |

## The picture

![Left: a swarm of dots per feature for 800 districts; high income pushes predictions up by as much as 200 thousand dollars, many people per home push them down. Right: a map of California where the location adds value along the coast near San Francisco, Los Angeles and San Diego, and removes it inland.](images/what-the-model-learned.png)

*SHAP values for 800 districts. Nobody told the model where the coast is.*

## Why it matters

People want reasons: the person whose loan was refused, the doctor who is asked to trust a warning, the regulator. And so do you, since a model with a great score can be great for the wrong reason. Explanations are the best tool for finding out before your users do.

## Intuition

You can't open a colleague's head either. But you can ask: *What if the income were higher? What if you didn't know the address?* The methods of this lesson interview a model in the same way. They change the question a little and compare the answers.

For a single prediction, think of a football team that won 3:0. Who gets the credit? Watch what changes when each player joins, in all possible orders, and take the average. Those are SHAP values.

## Definitions

| Word | Meaning |
|---|---|
| **global / local explanation** | how the model works in general / why it made this prediction |
| **permutation importance** | how much worse the model gets when a column is shuffled |
| **partial dependence** | the average prediction while one feature moves over its range |
| **ICE curve** | the same for a single row; the average of all ICE curves is the partial dependence |
| **interaction** | the effect of one feature depends on another |
| **SHAP value** | a feature's fair share of the difference between this prediction and the average prediction |
| **background** | the ordinary rows that a prediction is compared with |
| **surrogate** | a simple model that imitates the predictions of a complex one |
| **counterfactual** | the smallest change of the input that changes the decision |

## Results from the lesson

| | Typical error |
|---|---|
| linear regression, readable | $53,500 |
| gradient boosting, 300 trees | $29,400 |

| Shuffled | The typical error grows by |
|---|---|
| latitude alone / longitude alone | $70,000 / $62,000 |
| both **together** (exercise 3) | $48,000 |
| income | $30,000 |
| income, when the table also holds a near copy of it | $23,000 (and the copy: only $3,000) |

Shuffling latitude alone creates houses in the ocean, and exaggerates its importance. Twins hide each other. The method is simple; reading it takes care.

![Two waterfall charts for districts with the same income. In San Francisco, location, few people per home and old age push the prediction from 199 to 489 thousand dollars. Near Fresno, the location pulls it down to 97.](images/same-income-different-price.png)

*Two districts with the same income. The bars show how the model gets from the average price to its prediction.*

## The playground

| Section | What you do |
|---|---|
| Why this price? | travel through 16 towns with their waterfalls (works without a kernel) |
| The model as a landscape in 3D | rotate two-feature effects, with and without the ocean (works without a kernel) |
| Behind the average | see who gains and who loses (works without a kernel) |
| Fair shares by drawing lots | watch SHAP values settle down (works without a kernel) |
| Renovate a house | change features, watch price and explanation |
| Quiz | seven questions |

## Exercises

1. Who earned the bonus? Fair shares by orders.
2. For a linear model, it's one line.
3. Shuffle twins together.
4. When the average lies: ICE curves.
5. The smallest change that says yes: counterfactuals.
6. Challenge: 300 trees in eight sentences.

## Choosing at a glance

```mermaid
flowchart TD
    A["a question about a model"] --> B{"is a readable model<br/>nearly as good?"}
    B -- yes --> C["use it, and read it"]
    B -- no --> D{"about the whole model<br/>or one prediction?"}
    D -- "whole model" --> E{"which features,<br/>or how?"}
    E -- which --> F["permutation importance<br/>(group related columns)"]
    E -- how --> G["partial dependence + ICE"]
    D -- "one prediction" --> H{"why, or<br/>what to change?"}
    H -- why --> I["SHAP values"]
    H -- "what to change" --> J["counterfactual"]
    F --> K["does it make sense?<br/>one feature dominates? twins?"]
    G --> K
    I --> K
```

<details>
<summary><b>Deep dive: why exactly these shares?</b></summary>

Let $v(S)$ be the average prediction when only the features in the group $S$ are known, and $n$ the number of features. The share of feature $j$ is

$$\phi_j = \sum_{S \not\ni j} \frac{|S|!\,(n - |S| - 1)!}{n!}\, \bigl(v(S \cup \{j\}) - v(S)\bigr)$$

The fraction is the share of all $n!$ orders in which exactly the features in $S$ arrive before $j$.

Shapley proved that this is the **only** way to share that has these four properties:

1. **Efficiency:** the shares add up to $v(\text{all}) - v(\text{none})$.
2. **Symmetry:** two features that always contribute the same get the same share.
3. **Dummy:** a feature that never changes anything gets 0.
4. **Additivity:** the shares for the sum of two models are the sums of the shares. (So a forest can be explained tree by tree.)

**What does "unknown" mean?** We filled unknown features with values from background rows, independently of the known ones (the *interventional* version). Another choice draws them from rows that resemble the known part (the *conditional* version). The first stays true to the model, but asks about impossible rows. The second stays true to the data, but gives credit to features that the model doesn't use, because they are correlated with others. `shap.TreeExplainer` without background data uses a third, tree-based shortcut. That's why two correct programs can show different numbers for the same house.

</details>

## Summary

- If a readable model is nearly as good, use it.
- Importance says that the model uses a feature, not that the feature causes anything.
- Averages hide interactions: draw the single curves.
- SHAP values add up to the prediction. Always say compared with what.
- Group related features, on test data, with a decent model.
- One feature that explains everything is a leak until proven otherwise.

## Data and citation

R. Kelley Pace and Ronald Barry (1997), Sparse spatial autoregressions, *Statistics & Probability Letters* 33(3), 291-297; loaded with `sklearn.datasets.fetch_california_housing`. The `TaxPaid` column in the lesson is made up.

## Further reading

- Christoph Molnar, [*Interpretable Machine Learning*](https://christophm.github.io/interpretable-ml-book/): free online, the standard text.
- Scott Lundberg and Su-In Lee (2017), [A unified approach to interpreting model predictions](https://arxiv.org/abs/1705.07874).
- Cynthia Rudin (2019), [Stop explaining black box models for high stakes decisions](https://arxiv.org/abs/1811.10154).
- Sandra Wachter, Brent Mittelstadt and Chris Russell (2017), [Counterfactual explanations without opening the black box](https://arxiv.org/abs/1711.00399).
- [The `shap` documentation](https://shap.readthedocs.io/) and [scikit-learn: inspection](https://scikit-learn.org/stable/inspection.html).

## Navigation

← Previous: [M10-02 Recommender systems](../02-recommender-systems/) · ↑ [M10 Applied ML & Ethics](../) · Next: [M10-04 Bias, fairness and privacy](../04-bias-fairness-privacy/) →
