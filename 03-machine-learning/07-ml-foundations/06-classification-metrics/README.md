# Classification metrics

*M07 ML Foundations · Part 3: Machine Learning · Lesson 6 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/06-classification-metrics/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/06-classification-metrics/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/06-classification-metrics/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/06-classification-metrics/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn predicted probabilities into decisions with a **threshold**<br>• read a **confusion matrix** (TP, FP, FN, TN)<br>• explain the **accuracy trap** on imbalanced data<br>• compute **precision**, **recall**, **specificity** and **F1**, and trade them off by moving the threshold<br>• draw and read **ROC** and **precision-recall** curves, and know when ROC AUC flatters a model<br>• judge probabilities with **log loss**<br>• choose a threshold from the **cost** of each mistake |
| **Before you start** | [M07-05 Regression metrics](../05-regression-metrics/); for log loss, [M01-19 Entropy, cross-entropy and KL divergence](../../../01-math/01-statistics/19-entropy-cross-entropy-kl/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (the fraud data is about 66 MB, downloaded once) |
| **Data** | breast cancer (569 tumours, bundled with scikit-learn); credit-card fraud (284,807 transactions, 492 frauds, via OpenML; a simulated stand-in offline) |

## The picture

![Curve of the total cost of fraud against the decision threshold: the lowest cost is at 0.014, far below the default of 0.5.](images/choosing-a-threshold.png)

*Nobody says the threshold must be 0.5. When missing a fraud is expensive, 0.014 costs 29% less.*

## Why it matters

A classifier makes two kinds of mistakes: **false alarms** and **misses**. They rarely cost the same. Missing a cancer is far worse than ordering a second test, and a fraud team can only review so many alerts. A single number like accuracy hides which mistakes a model makes, and on imbalanced data it can look perfect for a model that catches nothing. Choosing the right metric and the right threshold is what turns a model's probabilities into good decisions.

## Intuition

The model gives each case a probability; a **threshold** turns it into yes or no. Lower the threshold and you catch more positives (higher **recall**), but you also raise more false alarms (lower **precision**). The **ROC** and **precision-recall** curves show every threshold at once. The ROC curve compares false alarms with the huge number of negatives, so it can look excellent when positives are rare. The PR curve compares them with the number of flagged cases, so it shows how many alerts would be wasted. **Log loss** skips the threshold and asks whether the probabilities themselves can be trusted.

## Results from the lesson

Logistic regression on standardised features, 70/30 stratified splits:

| Topic | Finding |
|---|---|
| confusion matrix | cancer at threshold 0.5: TN 103, FP 4, FN 4, TP 60 (accuracy 0.953, precision = recall = 0.938) |
| accuracy trap | always predicting "not fraud" scores 99.83% accuracy and catches nothing; the model scores 99.91% and catches 89 of 148 frauds |
| fraud at 0.5 | precision 0.864, recall 0.601, F1 0.709 |
| moving the threshold | cancer at 0.1: 1 miss, 14 false alarms; at 0.7: 5 misses, no false alarms |
| ROC vs PR | ROC AUC 0.992 (cancer) and 0.976 (fraud); fraud average precision only 0.728. Catching 85% of frauds means a false positive rate under 1%, yet 776 false alarms: precision 14% |
| AUC as ranking | the share of the 6,848 malignant-benign pairs ranked correctly equals the AUC, 0.9917 |
| log loss | cancer 0.107 vs 0.661 for the baseline; one confident mistake (p = 0.03 for a malignant tumour) makes up 19% of the total |
| costs | with €5 per alert and the amount of each missed fraud, the best threshold is about 0.014: 29% cheaper than 0.5 |

## The playground

| Section | What you do |
|---|---|
| Threshold explorer: breast cancer | slide the threshold; the confusion matrix, the metric bars and the points on the ROC and PR curves follow (works without a kernel) |
| Threshold explorer: fraud | the same for 85,443 transactions, with log-spaced thresholds (works without a kernel) |
| Imbalance lab | change the share of frauds from 0.17% to 50%; recall and ROC AUC stay put, precision and average precision soar |
| Cost lab | set the cost of an alert and of a missed fraud; find the cheapest threshold |
| Quiz: which metric? | seven scenarios: accuracy, precision, recall, ROC AUC, average precision or log loss? |

## Exercises

1. Compute the confusion-matrix counts, precision, recall and F1 from scratch.
2. The accuracy trap: 99.827% accuracy for a "model" that never flags fraud.
3. Choose a threshold for 95% recall on validation data, and see it reach only 92.2% on the test set.
4. Compute AUC by counting pairs, and show that cubing the scores keeps the AUC but worsens the log loss.
5. Write log loss from scratch; hard 0/1 predictions score 1.62, worse than the baseline.
6. Challenge: choose a cost-based fraud threshold on validation data (0.0185), which cuts the test cost by 25%.

## Choosing at a glance

| If... | Use |
|---|---|
| classes are balanced and both mistakes cost the same | accuracy |
| false alarms are expensive (spam, alerts that must be reviewed) | precision |
| misses are expensive (screening, fraud, safety) | recall |
| you need one number that balances precision and recall | F1 (or F-beta) |
| no threshold yet, roughly balanced classes | ROC AUC |
| no threshold yet, rare positives | average precision (PR curve) |
| the probabilities themselves are used | log loss |

<details>
<summary><b>Deep dive: why AUC is a ranking probability, and why prevalence moves precision but not ROC</b></summary>

Sort all cases by score and lower the threshold from the top. Each time it passes a positive, the ROC curve steps **up** by 1/P (P = number of positives); each time it passes a negative, it steps **right** by 1/N. The area under the staircase adds up, for every negative, the share of positives scored above it. Averaged over the negatives, that's the share of (positive, negative) pairs in the right order: **AUC = P(score of a random positive > score of a random negative)**, with ties counting half. This is the Mann-Whitney U statistic divided by P · N (M01-25), so the AUC is a rank test in disguise.

Both axes of the ROC curve are rates **within one class**: recall within the positives, the false positive rate within the negatives. Changing how many negatives there are (the prevalence) changes neither rate, so the curve and its AUC stay the same; the imbalance lab shows this. Precision mixes the classes: precision = TP / (TP + FP), and FP grows with the number of negatives. By Bayes' theorem (M01-10),

precision = recall · π / (recall · π + FPR · (1 − π)),

where π is the share of positives. With π = 0.0017, even a false positive rate of 0.9% outweighs a recall of 85%: precision 0.14, as in the lesson. That's why the PR curve, not the ROC curve, shows how useful a model is when positives are rare, and why precision measured on a rebalanced test set says little about production.

</details>

## Summary

- A threshold turns probabilities into decisions; the confusion matrix counts the four outcomes.
- Accuracy misleads on imbalanced data: compare with the majority-class baseline.
- Precision punishes false alarms; recall punishes misses; F1 is their harmonic mean. The threshold trades one for the other.
- ROC AUC measures ranking and ignores prevalence; with rare positives, check the PR curve and average precision.
- Log loss judges probabilities and punishes confident mistakes.
- Choose the threshold from the costs, on validation data.

## Data and citation

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B, CC BY 4.0. Bundled with scikit-learn as `load_breast_cancer`.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE Symposium on Computational Intelligence and Data Mining*. The credit-card fraud data, collected by Worldline and the Machine Learning Group of ULB, via OpenML (dataset 1597, licence: public).

## Further reading

- scikit-learn, [Classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics): definitions and examples of every metric here.
- scikit-learn, [Tuning the decision threshold for class prediction](https://scikit-learn.org/stable/modules/classification_threshold.html): `TunedThresholdClassifierCV`, which chooses a threshold by cross-validation.
- Takaya Saito and Marc Rehmsmeier (2015), "[The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets](https://doi.org/10.1371/journal.pone.0118432)", *PLoS ONE* 10(3).
- Tom Fawcett (2006), "[An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010)", *Pattern Recognition Letters* 27(8).

## Navigation

← Previous: [M07-05 Regression metrics](../05-regression-metrics/) · ↑ [M07 ML Foundations](../) · Next: [M07-07 Cross-validation](../07-cross-validation/) →
