# Handling Imbalanced Data

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 10 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/10-handling-imbalanced-data/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/10-handling-imbalanced-data/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/10-handling-imbalanced-data/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/10-handling-imbalanced-data/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see through the **accuracy trap** and choose better metrics<br>• explain undersampling, oversampling, **SMOTE** and class weights<br>• test them fairly, and know why they often don't help<br>• **repair probabilities** after resampling<br>• turn probabilities into decisions with costs or a limited number of checks<br>• avoid the leak that makes fraud models look perfect |
| **Before you start** | [M07-06 Classification metrics](../../07-ml-foundations/06-classification-metrics/), [M08-03 Logistic regression](../03-logistic-regression/), [M08-09 Gradient boosting](../09-gradient-boosting-xgboost-lightgbm/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab; the first run downloads about 66 MB |
| **Data** | [credit-card fraud](https://www.openml.org/d/1597) (284,807 card payments from two days in September 2013; Dal Pozzolo and others). Without internet, a simulated stand-in, and the notebooks say so |

## The picture

![Four scatter plots of the same blue and red points: the original, undersampled, oversampled and SMOTE versions, each with the dividing line of a logistic regression. In the three balanced versions the line has moved towards the blue points.](images/four-remedies.png)

*The original data and three ways to balance them. The black line is where the model switches from blue to red: balancing pushes it towards the blue points.*

## Why it matters

What we most want to find is often rare: fraud, disease, broken machines, customers about to leave. In the lesson's data, 1 payment in 583 is a fraud. A model that never raises an alarm is 99.83% accurate and worth nothing.

The usual advice is to balance the classes. The lesson tests it, and the result may surprise you: with a well-tuned model, **the untouched data won**. Recent research says much the same.

## Intuition

A guard watches an entrance where 1 visitor in 600 is a thief. To train the guard, you show a film in which every second visitor is a thief. The guard learns what thieves look like, but also learns that thieves are **everywhere**. On the first real day, thousands of honest visitors are stopped.

You could show a more realistic film. Or you could keep the guard and say: "be 600 times more sceptical about your suspicion". That's what correcting the odds, or moving the threshold, does.

## Definition and formula

Train on a changed mix, where only a share $\beta$ of the common class was kept. The model's odds are then too high by the factor $1/\beta$:

$$\frac{p}{1-p} = \beta \cdot \frac{p_{\text{model}}}{1-p_{\text{model}}}$$

With honest probabilities, the best threshold follows from the costs:

$$t^* = \frac{\text{cost of an alarm}}{\text{cost of a missed case}}$$

(Here, every alarm costs something, whether it's right or wrong.)

| Remedy | What it does | Watch out |
|---|---|---|
| **undersampling** | drops most common cases | loses information; fast with huge data |
| **oversampling** | repeats rare cases | copies leak if done before the split |
| **SMOTE** | invents rare cases between neighbours | draws bridges through empty space; numbers only |
| **class weights** | counts mistakes on rare cases more | probabilities become too high |
| **moving the threshold** | leaves data and model alone | needs costs, or a validation set |

## Results from the lesson

Boosting on 137,831 payments with 237 frauds, tested on 68,916 payments with 118 frauds:

| Training data | Average precision | Alarms at 0.5 | Frauds caught | Frauds the model expects |
|---|---|---|---|---|
| **as they are** | **0.83** | 97 | 92 | 112 |
| class weights | 0.74 | 997 | 103 | 4,548 |
| undersampling | 0.70 | 2,186 | 105 | 5,767 |
| oversampling | 0.75 | 453 | 101 | 1,536 |
| SMOTE | 0.71 | 805 | 102 | 2,349 |

| Topic | Finding |
|---|---|
| six other random splits | the same picture: 0.82 untouched, 0.66 to 0.74 balanced |
| an exception | logistic regression: ranking about equal, but a higher F1 with balancing once the threshold is tuned (0.79 against 0.75) |
| correcting the odds | log loss after undersampling falls from 0.110 to 0.005 |
| cost rule | €5 per alarm, €120 per miss: threshold 0.042 costs €3,145, threshold 0.5 costs €3,605, no model €14,160 |
| the leak | SMOTE before cross-validation reports 0.99; done properly, it's 0.72 |
| uncertainty | with 118 frauds, the average precision is known only to about ±0.06 |

The last digits differ slightly between library versions.

![Left: precision-recall curves of five boosting models; the black curve for the untouched data lies on top. Right: bars showing how many alarms each model raises: about 100 for the untouched data, hundreds to thousands for the balanced versions.](images/balancing-compared.png)

*Left: how well each model ranks the frauds. Right: how many alarms it raises at threshold 0.5. The green line marks the 118 real frauds. Balancing makes the model shout louder, not see better.*

## What to do, step by step

```mermaid
flowchart TD
    A["rare class"] --> B["train on the data as they are,<br/>stratified split, tune the model"]
    B --> C["judge with average precision<br/>and log loss"]
    C --> D{"are the costs known?"}
    D -- yes --> E["threshold = cost of an alarm /<br/>cost of a miss"]
    D -- "no, but only N checks" --> F["sort by probability,<br/>take the top N"]
    C --> G{"still too weak?"}
    G -- yes --> H["more positives, better features,<br/>then test balancing inside the pipeline"]
    H --> C
```

## The playground

| Section | What you do |
|---|---|
| The shrinking minority | make the red class rarer and watch the border retreat (works without a kernel) |
| SMOTE in 3D | rotate the invented points and find the bridges (works without a kernel) |
| Strategies, on and off | switch five remedies on and off on precision-recall curves (works without a kernel) |
| The landscape of costs | fly over threshold and cost ratio (works without a kernel) |
| Your own strategy | choose the balancing and the threshold for card fraud |
| Quiz: rare and important | seven questions |

## Exercises

1. The trap in numbers: a good medical test that "loses" against doing nothing.
2. Write SMOTE in four lines.
3. Repair the probabilities of a model trained on 1.9% of the data.
4. One hundred checks: choose a threshold for a small team.
5. Count the twins: why oversampling before the split looks perfect.
6. Challenge: save the most money with 300 checks. Catching fewer frauds can save more.

<details>
<summary><b>Deep dive: why the odds are multiplied by a constant</b></summary>

By Bayes' theorem, the odds of fraud given the features $x$ are

$$\frac{P(\text{fraud} \mid x)}{P(\text{normal} \mid x)} = \frac{P(x \mid \text{fraud})}{P(x \mid \text{normal})} \cdot \frac{P(\text{fraud})}{P(\text{normal})}$$

The first factor says how typical $x$ is of a fraud. The second is how common fraud is. Dropping normal payments **at random** leaves the first factor alone and changes only the second: if a share $\beta$ of the normal payments remains, the second factor becomes $1/\beta$ times as large. So the odds are multiplied by $1/\beta$ for every $x$, and multiplying by $\beta$ brings them back.

- The order of the cases doesn't change. So for a perfect model, balancing could not change the precision-recall curve at all.
- For a **real** model, it does change it: fewer data (undersampling), or a different emphasis while fitting (weights, SMOTE). That may help or hurt, and must be tested.
- For logistic regression, a constant factor on the odds is just another intercept. The weights change only as far as the straight-line model doesn't fit the data.

</details>

## Summary

- With rare classes, accuracy says nothing. Judge the ranking with average precision, the probabilities with log loss, and the decision with costs.
- Balancing mostly makes the model say "yes" more often. A lower threshold does the same, and keeps the probabilities honest.
- Tune the plain model first. Then test balancing like any other option, inside an imblearn pipeline.
- After undersampling, multiply the odds by $\beta$.
- Count the positives, not the rows, to know how sure you can be.

**This completes M08 Supervised Learning.** You now have linear and logistic regression, neighbours, naive Bayes, support vector machines, trees, forests and boosting in your toolbox, and you know how to compare them fairly.

## Data and citation

- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE Symposium Series on Computational Intelligence*, 159-166. Data collected by Worldline and the Machine Learning Group of the Université Libre de Bruxelles, via [OpenML 1597](https://www.openml.org/d/1597).

## Further reading

- Nitesh Chawla and others (2002), [SMOTE: synthetic minority over-sampling technique](https://arxiv.org/abs/1106.1813), *Journal of Artificial Intelligence Research* 16, 321-357.
- Ruben van den Goorbergh and others (2022), [The harm of class imbalance corrections for risk prediction models](https://doi.org/10.1093/jamia/ocac093), *Journal of the American Medical Informatics Association* 29(9), 1525-1534.
- Yotam Elor and Hadar Averbuch-Elor (2022), [To SMOTE, or not to SMOTE?](https://arxiv.org/abs/2201.08528)
- Charles Elkan (2001), The foundations of cost-sensitive learning, *Proceedings of IJCAI 2001*, 973-978.
- Takaya Saito and Marc Rehmsmeier (2015), The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets, *PLoS ONE* 10(3), e0118432.
- scikit-learn, [Tuning the decision threshold for class prediction](https://scikit-learn.org/stable/modules/classification_threshold.html).

## Navigation

← Previous: [M08-09 Gradient boosting](../09-gradient-boosting-xgboost-lightgbm/) · ↑ [M08 Supervised Learning](../) · Next module: [M09 Unsupervised Learning](../../09-unsupervised/) →
