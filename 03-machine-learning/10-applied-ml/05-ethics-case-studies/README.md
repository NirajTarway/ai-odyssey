# Ethics Case Studies

*M10 Applied ML & Ethics · Part 3: Machine Learning · Lesson 5 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/05-ethics-case-studies/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/05-ethics-case-studies/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/05-ethics-case-studies/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/05-ethics-case-studies/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • recognise the patterns behind five real cases: labels, targets, samples, base rates, misuse<br>• repeat the **COMPAS** analysis with the original data, and explain why both sides had correct numbers<br>• work out why a tiny error rate becomes a big problem in a search<br>• write a **model card**, and explain a model to someone who has to decide<br>• use a checklist before, during and after a project |
| **Before you start** | [M10-04 Bias, fairness and privacy](../04-bias-fairness-privacy/) |
| **Time** | about 70 minutes for the lesson, 75 for the exercises, and as long as you like for discussing |
| **Compute** | any computer, or Colab (each notebook runs in seconds) |
| **Data** | [ProPublica's COMPAS data](https://github.com/propublica/compas-analysis): 7,214 defendants from Broward County, Florida. Without internet, simulated people replace them, and the notebooks say so |

## The picture

![Two charts from the COMPAS data. Left: of the defendants who were not charged again, 45 percent of the Black and 23 percent of the white defendants had been labelled risky. Right: at each score, the share charged again is about the same in both groups.](images/two-true-pictures.png)

*One data set, two correct pictures, two kinds of fairness.*

## Why it matters

Nobody in these stories wanted to do harm, and none of the programs had a bug. The damage was decided earlier: in a meeting where somebody said "let's predict the costs", or afterwards, when somebody trusted a hit without checking. These are places where **you** will sit.

## The five cases

| Case | What went wrong | The lesson |
|---|---|---|
| **Hiring** (Amazon, 2014-2017) | the model learned from past decisions and punished the word "women's" | labels carry the habits of those who made them |
| **Criminal justice** (COMPAS, 2016) | error rates differ between Black and white defendants, although a score means the same for both | choose your kind of fairness, and publish the formula |
| **Health care** (2019) | costs were used in place of illness | the target is the most important decision |
| **Credit** (Apple Card, 2019-2021) | a scandal without unlawful discrimination, but nobody could explain the decisions | an anecdote calls for an audit; silence costs trust |
| **Faces** (2018-2020) | 0.8% errors for lighter-skinned men, up to 34.7% for darker-skinned women; an innocent man arrested | split results by group; a hit isn't a proof |

## COMPAS in numbers

| | Black defendants | white defendants |
|---|---|---|
| charged again within two years | 51% | 39% |
| not charged again, but labelled risky | **45%** | **23%** |
| charged again, but labelled low risk | 28% | 48% |
| a "risky" label is right | 63% | 59% |

| Prediction | Correct | AUC |
|---|---|---|
| COMPAS | 65% | 0.70 |
| age and number of earlier offences, nothing else | 68% | 0.72 |

The picture at the top shows both views: on the left ProPublica's, on the right the maker's. Both are correct.

![Curves of the chance of at least one false hit against the size of the database, for several error rates. Each curve climbs from nearly 0 to nearly 100 percent as the database grows.](images/rare-errors-in-a-million.png)

*One face search: the more photos a program looks through, the surer it is to find somebody, even if the right person isn't there.*

## Words

| Word | Meaning |
|---|---|
| **model card** | one or two pages that say what a model is for, how it was tested, by group, and what it must not be used for |
| **automation bias** | people trust a machine's answer more than their own judgement |
| **human oversight** | a person who has the time, the knowledge and the right to say no |
| **high-risk system** | in the EU's AI Act: a use such as hiring, credit or justice, with duties to document, test and supervise |

## The checklist

**Before you build**
1. Who is affected, and who isn't at the table?
2. What happens to a person when the model is wrong? Can they object?
3. Is the target what you really want, or only what's easy to measure? Who created the labels?
4. Is there a simpler solution? Should this be built at all?

**While you build**

5. Who is missing from the data?
6. Which kind of fairness, and why? Decide before you see the results.
7. Is a simple, readable model nearly as good?
8. Results for each group and combination of groups, with ranges.

**Before and after the launch**

9. A model card, with the uses that aren't allowed.
10. Who decides in the end?
11. How will you notice problems, and who can switch it off?
12. How long do you keep the data, and who can see it?

## The playground

| Section | What you do |
|---|---|
| You set the bar | move the COMPAS threshold (works without a kernel) |
| One in a million, a million times | rotate the arithmetic of face searches in 3D (works without a kernel) |
| The wrong target | see who gets help when costs stand in for illness (works without a kernel) |
| Take a side | five dilemmas, with the best argument of the other side |
| Check your own project | tick the checklist, get a draft of a model card |
| Quiz | seven questions |

## Exercises

1. Reflection: the letter to the judge.
2. Reflection: what are we really measuring?
3. The same audit, another group.
4. How many innocent people? Face recognition in a stadium.
5. Is the gap real, or chance? A bootstrap range.
6. Challenge: a model that you'd sign, with its model card.

## Where could it go wrong?

```mermaid
flowchart LR
    A["purpose"] --> B["target and labels"] --> C["data"] --> D["model"] --> E["use"] --> F["new data"]
    F -. "feedback" .-> C
    A -.- A1["should it exist?"]
    B -.- B1["hiring, health care"]
    C -.- C1["faces: who is missing?"]
    D -.- D1["COMPAS: which fairness?"]
    E -.- E1["Detroit: a hit isn't a proof"]
```

<details>
<summary><b>Deep dive: the arithmetic of a search</b></summary>

A program compares two faces and wrongly says "same person" with probability $e$. In a search, one photo is compared with $N$ others. If the person isn't among them, the chance of at least one wrong hit is

$$P = 1 - (1 - e)^N \approx 1 - \mathrm{e}^{-eN}$$

(the right-hand $\mathrm{e}$ is Euler's number). What counts is the **product** $eN$, the expected number of wrong hits. For $eN = 1$, the chance is already 63%. So the exactness has to grow as fast as the database.

If the error rate is $k$ times higher for a group with the share $s$ in the database, this group supplies the share

$$\frac{k s}{k s + (1 - s)}$$

of all wrong hits. With $s$ = 13% and $k$ = 10, that's 60% of the wrongly suspected people.

</details>

## Summary

- None of the cases was a programming error. They began with labels, targets, samples and uses.
- Both sides of the COMPAS debate had correct numbers, and wanted different kinds of fairness.
- Averages hide the worst cases. Split the results by group.
- Rare errors become certain ones when you search millions.
- Outsiders find what insiders overlook. Make checking possible.
- You're allowed to say: we shouldn't build this.

## Data and citation

Julia Angwin, Jeff Larson, Surya Mattu and Lauren Kirchner (2016), [Machine bias](https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing), ProPublica; [data and code](https://github.com/propublica/compas-analysis).

**How we treat it.** The original file holds names, birth dates and case numbers of real people, and has no explicit licence. The notebooks load it from ProPublica when you run them, read only seven columns, and show groups, never single persons. This course doesn't store or redistribute the file. The hiring and health care examples are simulated.

## Further reading

- Cathy O'Neil (2016), *Weapons of Math Destruction*, Crown.
- Ziad Obermeyer and others (2019), [Dissecting racial bias in an algorithm used to manage the health of populations](https://doi.org/10.1126/science.aax2342), *Science* 366, 447-453.
- Joy Buolamwini and Timnit Gebru (2018), [Gender shades](https://proceedings.mlr.press/v81/buolamwini18a.html).
- Margaret Mitchell and others (2019), [Model cards for model reporting](https://arxiv.org/abs/1810.03993).
- [AI Incident Database](https://incidentdatabase.ai/): hundreds of further cases.

## Navigation

← Previous: [M10-04 Bias, fairness and privacy](../04-bias-fairness-privacy/) · ↑ [M10 Applied ML & Ethics](../) · Next: [Part 3 capstone project](../../capstone/) →
