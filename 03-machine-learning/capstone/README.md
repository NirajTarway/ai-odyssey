# Capstone: Predictive model with an evaluation report

*Part 3: Machine Learning · Capstone project*

| Notebook | Open |
|---|---|
| Starter (milestones, TODOs, automatic checkpoints) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/capstone/starter.ipynb) |
| Reference solution (one complete worked answer) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/capstone/reference_solution.ipynb) |

## The brief

A telephone and internet company loses a quarter of its customers. It can make a retention offer, but each one costs 60 dollars. **Predict who is about to leave, decide whom to call, and convince a manager with a one-page report.**

On the way you build, tune and compare **at least three models**, evaluate them with proper cross-validation, explain your choice with **SHAP**, and check whether the result is **fair**.

This isn't a normal lesson: **you make the decisions**. The starter gives you a data loader, the company's costs, seven milestones, and checkpoints that test your variables. It doesn't give you step-by-step code. Open the reference solution only after you've tried.

| | |
|---|---|
| **Skills** | everything from [M07 ML Foundations](../07-ml-foundations/), [M08 Supervised Learning](../08-supervised/) and [M10 Applied ML & Ethics](../10-applied-ml/) |
| **Time** | about 8 to 12 hours, over several sessions |
| **Compute** | any laptop or free Google Colab; the data is 1 MB, and the whole reference solution runs in a few minutes |
| **You hand in** | your notebook, ending with a model card and a one-page report for somebody who doesn't know what AUC is |

![Two charts. Left: average precision of seven approaches; a random list gets 0.27, a simple rule 0.52, and logistic regression, random forest and tuned boosting are level at 0.67. Right: the differences from logistic regression in 20 folds scatter around zero.](images/three-models-level.png)

*From the reference solution. The three best models are level, so the choice needs a better reason than the third decimal.*

## Goals

By the end you will have:

1. turned a business question into a prediction **and a decision**, with a price for each kind of mistake
2. found out what odd values **mean** before replacing them, and which columns say the same thing twice
3. compared tuned models with honest baselines, on folds that they hadn't been tuned on
4. checked whether your probabilities are right, and used them to decide
5. explained the model as a whole and for one customer, without confusing patterns with causes
6. examined who benefits and who is overlooked, with ranges for small groups
7. used a test set **once**, and written a report that says what you don't know

## Milestones

```mermaid
flowchart LR
    A["1 Frame<br>decision, costs, metric"] --> B["2 Clean, split, look"] --> C["3 Baselines,<br>three or more models"] --> D["4 Whom to call?"]
    D --> E["5 Explain"] --> F["6 Fair?"] --> G["7 Final exam,<br>report"]
    B -. "the test set waits in a drawer" .-> G
```

| # | Milestone | You'll use | Checkpoint |
|---|---|---|---|
| 1 | **Frame the problem**: who decides what, what a mistake costs, which metric | [workflow](../07-ml-foundations/02-ml-workflow-scikit-learn/), [classification metrics](../07-ml-foundations/06-classification-metrics/) | six questions answered, before any code |
| 2 | **Clean, split, look** | [missing values](../../02-data-science/04-data-wrangling/04-handling-missing-values/), [splits](../07-ml-foundations/03-train-validation-test-splits/) | `check_split()` |
| 3 | **Baselines, then models**: pipelines, tuning, comparison on the same folds | [pipelines](../07-ml-foundations/09-pipelines-reproducibility/), [tuning](../07-ml-foundations/08-hyperparameter-tuning/), [cross-validation](../07-ml-foundations/07-cross-validation/), [M08](../08-supervised/) | `check_models()`, and a choice with a reason |
| 4 | **From a probability to a decision**: calibration, costs, what if the guesses are wrong? | [logistic regression](../08-supervised/03-logistic-regression/), [imbalanced data](../08-supervised/10-handling-imbalanced-data/) | `check_decision()` |
| 5 | **Explain** the model and one customer | [interpretability](../10-applied-ml/03-model-interpretability/) | `check_explanation()` |
| 6 | **Is it fair?** Groups, combinations, ranges | [bias and fairness](../10-applied-ml/04-bias-fairness-privacy/) | `check_audit()`, and a decision |
| 7 | **The final exam and the report** | [ethics case studies](../10-applied-ml/05-ethics-case-studies/), [bootstrap](../../01-math/01-statistics/27-bootstrapping-permutation-tests/) | `check_final()`, model card, report |

## Datasets

**Suggested: Telco customer churn** ([IBM on GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d), licence **Apache 2.0**). 7,043 customers of a **fictional** company, with 21 columns: contract, services, bills, months as a customer, a few personal facts, and whether they left within the last month. The starter's `load_telco()` downloads a pinned version. Without internet it makes up customers with the same columns.

It looks clean, but it isn't: one column of numbers is text, some words repeat a fact from another column, and two columns could be calculated from the others.

**Alternatives** (replace the loader, and adapt the costs and checkpoints):

- **Ames Housing** (regression; `sklearn.datasets.fetch_openml(name="ames_housing", version=1)`): predict the prices of 2,930 houses from 80 columns. Many "missing" values mean "there is none". Use the mean absolute error, and ask for which neighbourhoods the model is worst. A decision could be: which houses are offered below their value?
- **UCI Adult** (classification; [archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult), CC BY 4.0): income above 50,000 dollars, 1994. The best choice if fairness interests you most. You know it from [M10-04](../10-applied-ml/04-bias-fairness-privacy/), so go further: missing values marked "?", three fairness definitions, a mitigation, and your reasons.
- **UCI Bank Marketing** (classification; [archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), CC BY 4.0): who says yes on the telephone? There's a famous leak: the column `duration` is only known *after* the call.

## Self-assessment rubric

Score each row from 1 to 4. 15 or more out of 20 is a strong project.

| Criterion | 1: beginning | 2: developing | 3: proficient | 4: excellent |
|---|---|---|---|---|
| **Framing and data** | data used as loaded | problems found, reasons missing | decision, costs and metric fixed first; odd values understood | as 3, plus: redundant columns found, and every choice tested |
| **Honest evaluation** | score on the training data | one split, or preparation outside the pipeline | pipelines, cross-validation, baselines, test set used once | as 3, plus: ranges, differences fold by fold, promise compared with the test |
| **Models and tuning** | one model | several models, not tuned, or tuned unequally | at least three tuned models on the same folds, a choice with a reason | as 3, plus: a simple model gets a fair chance, and extra complexity has to earn its place |
| **Decision and explanation** | the default threshold of 50% | a threshold from a metric; importances without comment | a rule from costs, calibration checked, SHAP values that add up, one customer explained | as 3, plus: what happens if the guesses are wrong, and patterns kept apart from causes |
| **Fairness and communication** | not looked at | one group, one number | several groups with ranges, a decision with reasons, a report without jargon | as 3, plus: combinations, forbidden uses, and a next step that would prove the benefit |

## Tips

- **Finish a simple version first**: one baseline, one logistic regression, one decision, one paragraph. Improve afterwards.
- **If a score looks too good, it is.** An AUC above 0.9 on this data means that something leaks.
- **Don't "repair" the imbalance** without a reason. With 27% leavers, class weights or copies mainly make the probabilities wrong.
- **Write down what didn't help**, too. "Three new features, no gain" is a result.
- **Say the numbers aloud.** "Of 100 people we call, 60 really want to leave" beats "precision 0.6".

## What the reference solution found

<details>
<summary><b>Open this after your own attempt</b></summary>

1. **One new feature mattered**: the logarithm of the months as a customer. It lifted average precision from 0.656 to 0.669. The two dollar columns add nothing, because the monthly bill is the sum of the service prices (99.9% explained).
2. **Three models are level** at 0.67: logistic regression, random forest and tuned boosting. A simple rule gets 0.52, and boosting with default settings 0.65. The solution takes logistic regression: just as good, well calibrated, and explained exactly.
3. **The decision needs the bill, not only the risk.** Calling when the *expected gain* is above zero earns about 8,300 dollars per 1,000 customers. The best single threshold earns 7,700. Calling all customers with a monthly contract **loses** 2,400, and calling everybody 24,700.
4. **Everything rests on a guess**: that 30% stay because of the offer. At 10%, the same list loses 7,100 dollars per 1,000 customers. So the report recommends an experiment before the campaign.
5. **Fairness:** no difference between women and men. Of the leavers aged 65 or older 68% get a call, of the younger ones 52%, because the older ones leave more often. Acceptable for an offer, not for prices.
6. **The final test** kept the promise: average precision 0.68 (0.63 to 0.73), gain 9,000 dollars (6,900 to 11,200).

![Gain per 1,000 new customers against the share of customers called. Calling in the order of expected gain rises to about 9,000 dollars at 25 percent and then falls to minus 23,500 dollars when everybody is called. Calling in random order loses money from the start.](images/call-then-stop.png)

*New customers: call the right ones, then stop. In the notebook, a slider changes the share who stay because of the offer.*

</details>

Your answer may differ and still be excellent.

## Navigation

← Back to [Part 3: Machine Learning](../) · Last lesson: [M10-05 Ethics case studies](../10-applied-ml/05-ethics-case-studies/) · Next part: [Part 4: Deep Learning](../../04-deep-learning/) →
