# The data science lifecycle and roles

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 1 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/01-data-science-lifecycle-roles/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/01-data-science-lifecycle-roles/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/01-data-science-lifecycle-roles/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/01-data-science-lifecycle-roles/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn a business question into a data question with a measure of success<br>• name and explain the six stages of the **CRISP-DM** lifecycle<br>• walk a project (customer churn) through every stage<br>• describe the roles in a data team and what each one does<br>• see where each later module of this course fits |
| **Before you start** | [M00 Python for Data Science](../../../00-foundations/00-python/) and [M01 Statistics](../../../01-math/01-statistics/) |
| **Time** | about 45 minutes for the lesson, 45 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | a **simulated** customer table for "StreamBox", a made-up streaming service: 3,000 customers, their contract, plan, tenure, viewing hours, support calls and whether they cancelled. The values are invented with a fixed seed, so everyone gets the same table and it can be shared freely. |

## The picture

![Circular diagram of the six CRISP-DM stages: business understanding, data understanding, data preparation, modelling, evaluation and deployment, with an arrow from evaluation back to the start.](images/crisp-dm.png)

*A data project is a loop, not a line, and the modelling is one stage of six.*

## Why it matters

Data projects rarely fail because of the maths. They fail because they answer the wrong question, use data that doesn't fit it, or produce a result nobody uses. A **lifecycle** is a shared checklist of the stages every project goes through, so that none is skipped, and a common language for a team. This module (M04) is about the stages where most of a project's time goes: getting, cleaning and shaping data.

## Intuition

Think of a doctor. They don't start with the prescription: they ask what's wrong (**business understanding**), examine and run tests (**data understanding**), get the samples ready for the lab (**data preparation**), make a diagnosis (**modelling**), check that the treatment works (**evaluation**) and follow up (**deployment** and monitoring). If the treatment doesn't work, they go back to the questions. CRISP-DM is the same loop for data.

## The six stages of CRISP-DM

```text
   1. Business understanding ──▶ 2. Data understanding
             ▲                              │
             │                              ▼
   6. Deployment                  3. Data preparation
             ▲                              │
             │                              ▼
   5. Evaluation  ◀───────────── 4. Modelling
        (and back to 1 when the result isn't good enough)
```

| Stage | The question it answers | In the churn case | Learn it in |
|---|---|---|---|
| 1. Business understanding | What decision are we supporting, and how will we know it worked? | choose ~300 customers a month for a half-price retention offer | this lesson; [M10](../../../03-machine-learning/10-applied-ml/) |
| 2. Data understanding | What data do we have, and what does it say? | 8.4% churned last month; monthly contracts churn 3 times as often as annual ones | [M01](../../../01-math/01-statistics/), [M05](../../05-eda-viz/) |
| 3. Data preparation | How do we make a clean table for analysis? | fill 83 missing viewing hours; build four risk factors | M04 (this module), [M06](../../06-feature-engineering/) |
| 4. Modelling | What rule or model predicts the target? | a risk score: the number of risk factors (0-4) | [M07](../../../03-machine-learning/07-ml-foundations/) onwards |
| 5. Evaluation | Does it meet the business goal? | 279 customers flagged; 26.5% of them churn, 3.2 times a random pick, but only 29% of all churners are on the list | [M07](../../../03-machine-learning/07-ml-foundations/), [M01-28 A/B testing](../../../01-math/01-statistics/28-ab-testing-case-study/) |
| 6. Deployment | How does the result reach its users and keep working? | a monthly CSV for the retention team, then monitoring | [M20](../../../06-production/20-mlops/) |

CRISP-DM dates from 1999 and is still the most widely used process model. Others (Microsoft's TDSP, the "OSEMN" acronym, company-specific versions) rename or split the stages, but the loop is the same.

## Roles in a data team

| Role | Main work | Stages | In this course |
|---|---|---|---|
| **Data analyst** | answers business questions with data: reports, dashboards, ad-hoc analysis | 1, 2, 5 | M01, M04, M05 |
| **Data scientist** | frames problems, explores data, builds and evaluates models, runs experiments | 1-5 | almost everything |
| **Data engineer** | builds reliable pipelines that collect, store and clean data at scale | 3, 6 | M04, M20 |
| **ML engineer** | turns models into dependable software: training pipelines, serving, monitoring | 4, 6 | M07-M14, M20 |
| **Analytics engineer** | models and documents data in the warehouse so analysts can trust it | 3 | M04 |
| **Product manager / domain expert** | sets the goal and decides what to do with the result | 1, 5, 6 | |

In a small company one person may do all of it. In every role, the skill most often valued is explaining results to people who aren't data specialists.

## Results from the lesson

| Question | Answer |
|---|---|
| churn last month | **8.4%** (252 of 3,000 customers), about $3,000 of monthly revenue |
| biggest difference | **monthly contracts 11.6% vs annual 3.8%**; new customers (1-3 months) 11.7% vs 3.9% after two years; the plan barely matters |
| the risk score works? | churn rises with each factor: **2.3%** with none, **11%** with two, **26%** with three, **38%** with four |
| the list for ~300 offers (3+ factors) | **279 customers**, churn rate **26.5%** (3.2 times random), **29%** of all churners |
| what's still unknown | whether the offer changes anyone's mind: that needs an experiment |

## The playground

| Section | What you do |
|---|---|
| The lifecycle map | click a stage to see its questions, the churn example and links to the modules that teach it (works without a kernel) |
| Who does what? | a heatmap of how much each role works in each stage (works without a kernel) |
| Build a churn rule | choose risk factors and a threshold; see the list size, hit rate and coverage |
| The threshold trade-off | slide the risk-score threshold against the 300-offer budget (works without a kernel) |

<details>
<summary><b>Deep dive: why the evaluation stage is about the business, not the score</b></summary>

A model can have an excellent statistical score and still be useless. In the churn case, two numbers describe the list: the **hit rate** (of the customers we contact, the share who would have churned) and the **coverage** (of all churners, the share we contact). ML calls them precision and recall ([M07-06](../../../03-machine-learning/07-ml-foundations/06-classification-metrics/)). Neither says whether the project makes money.

For that you need the costs and benefits: the offer costs half a month's fee per contacted customer, and each churner it keeps is worth several months of fees. The exercises' challenge shows that sending the offer to a long list loses thousands every month, while the 279-customer list breaks even only if the offer keeps about **31%** of would-be churners. That success rate isn't in last month's data. It can only be measured with an **experiment**: offer it to a random half of the list and compare their churn with the other half ([M01-28](../../../01-math/01-statistics/28-ab-testing-case-study/)).

So evaluation asks three questions: does the model rank well (the risk score does), does it fit the constraints (279 within ~300), and does acting on it pay off (to be tested)? A project that skips the third question can't tell whether it helped.

</details>

## Summary

- Start from the **business decision**; write down the data question, the success measure and the constraints.
- **CRISP-DM**: business understanding → data understanding → data preparation → modelling → evaluation → deployment, in a loop.
- Understanding and preparing data usually takes most of the time; that's this module and the next two.
- Evaluate against the business goal; an experiment is often the only way to know whether an action works.
- Data teams combine analysts, scientists, data engineers, ML engineers, analytics engineers and product people.

## Further reading

- Wikipedia: [Cross-industry standard process for data mining](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining).
- Foster Provost and Tom Fawcett, *Data Science for Business* (O'Reilly, 2013), chapters 1-2 and 7: business problems and expected value.

## Navigation

← Previous: [M03 Calculus & Optimization](../../../01-math/03-calculus/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-02 Getting data: files, APIs, web scraping](../02-getting-data-files-apis-scraping/) →
