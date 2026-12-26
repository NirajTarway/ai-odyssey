# Bias, Fairness and Privacy

*M10 Applied ML & Ethics · Part 3: Machine Learning · Lesson 4 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/04-bias-fairness-privacy/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/04-bias-fairness-privacy/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/04-bias-fairness-privacy/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/04-bias-fairness-privacy/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • **audit** a model: rates for each group, and the gaps between them<br>• see why leaving out a column doesn't make a model fair (**proxies**)<br>• recognise where bias comes from, including the kind that no test score shows<br>• tell three definitions of **fairness** apart, and why they exclude each other<br>• repair a model before, during and after the training, and name the price<br>• judge whether data is anonymous, and use **differential privacy** |
| **Before you start** | [M07-06 classification metrics](../../07-ml-foundations/06-classification-metrics/), [M10-03 interpretability](../03-model-interpretability/) |
| **Time** | about 75 minutes for the lesson, 70 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in about 1 minute) |
| **Data** | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult): 32,561 people from the US census of 1994, with the categories of that time. Without internet, simulated people replace them, and the notebooks say so |

## The picture

![Accuracy against the gap in offers between men and women. From a gap of 0.17 at 87.2 percent accuracy, the curve falls slowly at first and then faster, to 85 percent at no gap. Reweighing, a fairlearn search and two threshold rules lie on or near the curve.](images/the-price-of-fairness.png)

*What it costs to close the gap in offers. The first steps are cheap; which point to choose isn't a question for statistics.*

## Why it matters

A model that decides about people repeats what it finds in the data, at a speed and scale no human clerk could reach. Most unfair models weren't built by unfair people. They were built by people who looked only at the accuracy.

## Intuition

A new employee is told: "Do it as we've always done it." They're diligent, fast, and copy every habit of the office, also the bad ones. They'd even be praised for it, since their decisions match the old ones perfectly. That's what training on historical decisions means.

And fairness? Two children share a cake. Equal pieces? The bigger piece for the hungrier one? For the one who baked it? All three sound fair, and you can't do all three. You have to say which one you mean.

## Definitions

| Word | Meaning |
|---|---|
| **proxy** | a column that stands in for another, such as "husband" for "male" |
| **selection rate** | share of a group that gets a yes |
| **demographic parity** | equal selection rates |
| **equal opportunity** | equal true positive rates: the same chance for those who deserve a yes |
| **equalized odds** | equal true positive **and** false positive rates |
| **calibration, predictive parity** | a score, or a yes, means the same in every group |
| **reweighing** | training weights that remove the connection between group and label |
| **k-anonymity** | everybody shares their facts with at least $k - 1$ others |
| **differential privacy** | noise that makes an answer look nearly the same with and without any one person; $\varepsilon$ sets how much |

## Results from the lesson

The model never sees the sex of a person.

| | Men | Women |
|---|---|---|
| have a high income | 31% | 11% |
| get an offer | 26% | 9% |
| of those with a high income, found by the model | 66% | 60% |
| a score of 70% means | about 70% | about 70% |

| Repair | Accuracy | Gap in offers | Gap in TPR |
|---|---|---|---|
| none | 87.2% | 0.17 | 0.05 |
| before: reweighing | 86.6% | 0.10 | 0.12 |
| during: fairlearn search | 85.3% | 0.03 | 0.26 |
| after: thresholds for equal offers | 85.0% | **0.01** | 0.32 |
| after: thresholds for equal opportunity | 87.2% | 0.16 | **0.01** |

Closing one gap opens the other.

![Bar chart: the share of people who are the only one with their facts grows from 0% for age and sex to 37% for seven everyday facts. With coarser facts it is 5%.](images/a-fingerprint-of-facts.png)

*No names in the table, and still a third of the people can be told apart by seven everyday facts.*

## The playground

| Section | What you do |
|---|---|
| 200 people, four rules | see who gets an offer, person by person (works without a kernel) |
| The accuracy mountain in 3D | walk along the paths of fairness (works without a kernel) |
| The law of arithmetic | move the base rate, watch equality break (works without a kernel) |
| Are you unique? | add facts until people stand alone (works without a kernel) |
| Hide in the noise | turn the privacy knob (works without a kernel) |
| You set the thresholds | look for a compromise you can defend |
| Quiz | seven questions |

## Exercises

1. The four-fifths rule.
2. How anonymous is the table?
3. Equal opportunity by hand.
4. Weights that make sex and income unrelated.
5. The secret coin: honest answers to embarrassing questions.
6. Challenge: fair without asking.

## Choosing at a glance

```mermaid
flowchart TD
    A["a model that affects people"] --> B{"should it be<br/>built at all?"}
    B -- no --> Z["stop"]
    B -- yes --> C{"can you trust<br/>the label?"}
    C -- no --> D["find a better label,<br/>or aim for equal access:<br/>demographic parity"]
    C -- yes --> E{"what hurts most?"}
    E -- "deserving people overlooked" --> F["equal opportunity"]
    E -- "both kinds of mistakes" --> G["equalized odds"]
    E -- "a score that misleads" --> H["calibration in each group"]
    D --> I["audit by group, with ranges;<br/>also combinations of groups"]
    F --> I
    G --> I
    H --> I
    I --> J["repair, write down the choice<br/>and its reasons, keep watching"]
```

<details>
<summary><b>Deep dive: where the formula comes from, and what ε guarantees</b></summary>

**The formula.** In a group of $n$ people with a share $p$ of positives, the numbers of right and wrong yes are $n\,p\,\text{TPR}$ and $n\,(1-p)\,\text{FPR}$. The precision is their share:

$$\text{PPV} = \frac{p\,\text{TPR}}{p\,\text{TPR} + (1-p)\,\text{FPR}} \quad\Rightarrow\quad \text{FPR} = \frac{p}{1-p} \cdot \frac{1-\text{PPV}}{\text{PPV}} \cdot \text{TPR}$$

With equal PPV and TPR, the FPR depends only on $p$. The exceptions: equal base rates, or a perfect model (PPV = 1, FPR = 0).

**Differential privacy.** A method $M$ is $\varepsilon$-differentially private if for any two tables $D$ and $D'$ that differ in one person, and any set of answers $S$:

$$P(M(D) \in S) \le e^{\varepsilon}\, P(M(D') \in S)$$

For a count, one person changes the result by at most 1. The density of Laplace noise with scale $1/\varepsilon$ changes by at most the factor $e^{\varepsilon}$ when it's moved by 1. So the condition holds.

**The spy.** Someone who has to guess between two equally likely tables is right with probability at most $e^\varepsilon / (1 + e^\varepsilon)$. For a Laplace count, the best guess (is the answer above 13.5?) is right with $1 - \tfrac12 e^{-\varepsilon/2}$, a bit less.

**The budget.** Two answers with $\varepsilon_1$ and $\varepsilon_2$ together cost $\varepsilon_1 + \varepsilon_2$. Ask often enough, and the secret is out.

</details>

## Summary

- Audit every model that affects people, group by group, and give ranges.
- Blindness isn't fairness: proxies know what you left out.
- Fairness definitions exclude each other when base rates differ. Choose one, and say why.
- A biased label is invisible in every score.
- The first steps of a repair cost little accuracy.
- Without names isn't anonymous. Collect less, coarsen, add noise.

## Data and citation

Barry Becker and Ronny Kohavi (1996), Adult, UCI Machine Learning Repository. [doi:10.24432/C5XW20](https://doi.org/10.24432/C5XW20). CC BY 4.0. The hiring example in section 3 of the lesson is simulated.

## Further reading

- Solon Barocas, Moritz Hardt and Arvind Narayanan (2023), [*Fairness and Machine Learning*](https://fairmlbook.org/): free online.
- [fairlearn user guide](https://fairlearn.org/stable/user_guide/index.html).
- Cynthia Dwork and Aaron Roth (2014), [*The Algorithmic Foundations of Differential Privacy*](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf): free online.
- Frances Ding and others (2021), [Retiring Adult](https://arxiv.org/abs/2108.04884): what's wrong with this data set, and newer census data to replace it.

## Navigation

← Previous: [M10-03 Model interpretability](../03-model-interpretability/) · ↑ [M10 Applied ML & Ethics](../) · Next: [M10-05 Ethics case studies](../05-ethics-case-studies/) →
