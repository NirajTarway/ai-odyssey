# LLM limitations

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 7 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/07-llm-limitations/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/07-llm-limitations/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/07-llm-limitations/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/07-llm-limitations/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • spot an invented answer (a hallucination)<br>• test a model with questions whose answers you know<br>• check whether it admits that it doesn't know<br>• handle the knowledge cutoff and long lists<br>• test wordings, order and bias<br>• choose the right repair |
| **Before you start** | [M15-03 How large language models work](../03-how-llms-work/), [M15-04 Temperature, top-k and top-p](../04-temperature-top-k-top-p/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson need two to five minutes, plus 540 MB of downloads the first time |
| **Models** | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache 2.0). Recorded results from Qwen3, 0.6B to 8B (Apache 2.0) |

## The picture

![A chart with four groups of things, from nearly unknown to famous, to the right, and the share of right answers upwards. Five lines show five model sizes. All are near zero for nearly unknown things, and they rise to at most 76% for famous ones.](images/the-edge-of-knowledge.png)

*A larger model knows more, but every model comes to the end of its knowledge.*

## Why it matters

A language model never sounds unsure. It writes its wrong answers in the same friendly, fluent style as its right ones. If you build something with it, or just ask it for advice, you need to know **where** it fails, **why**, and what helps.

## Intuition

Think of a student in an exam who never leaves a line empty. If they know the answer, they write it. If they don't, they write something that **sounds** right. Both look the same on paper.

A language model writes the next token that's **likely**. It doesn't look anything up. For things it has read about often, "likely" and "true" are mostly the same. For rare things, they aren't.

The simplest repair is an open book: you put the fact into the prompt. Then the model doesn't have to **know** it, only to **read** it.

## Definitions

| Term | Meaning |
|---|---|
| hallucination | a text that sounds right but is made up |
| ground truth | the known right answers that you compare with |
| knowledge cutoff | the day when the training data ends |
| context window | the largest number of tokens that a model can see at once |
| lost in the middle | a model finds things at the start and the end of a long text better than in the middle |
| calibrated | of all answers with a chance of 90%, about 90% are right |
| bias | a habit or prejudice that the model has learnt from its texts |
| RAG | retrieval-augmented generation: a search finds the right text, and the model reads it |

## From a question to an answer

```mermaid
flowchart LR
    Q["question"] --> L["model writes<br>likely text"]
    L -->|"often read about"| T["true"]
    L -->|"rare, new or private"| I["invented"]
    F["fact in the prompt"] -->|"repair: read it"| L
```

## The formulas

**What is a guess worth?** A right answer gives 1 point. A wrong answer costs some points, the penalty. Saying "I don't know" gives 0. If your chance of being right is $p$:

$$\text{points of a guess} = p - (1 - p) \times \text{penalty}$$

A guess is worth it if this is positive, so if

$$p > \frac{\text{penalty}}{1 + \text{penalty}}$$

By hand, with $p = 0.6$:

| Penalty | Points of a guess | Guess if you're more than ... sure |
|---|---|---|
| 1 | $0.6 - 0.4 \times 1 = 0.2$ | $1 / 2$ = 50% |
| 3 | $0.6 - 0.4 \times 3 = -0.6$ | $3 / 4$ = 75% |

With no penalty, you should always guess. Most tests for language models work like this.

## Results

**Fame decides.** 300 questions from PopQA, right answers by how famous the thing is:

| Model | Nearly unknown | Little known | Known | Famous |
|---|---|---|---|---|
| SmolLM2-135M | 0% | 0% | 1% | 33% |
| Qwen3 0.6B | 0% | 0% | 1% | 29% |
| Qwen3 1.7B | 3% | 3% | 4% | 51% |
| Qwen3 4B | 0% | 4% | 25% | 65% |
| Qwen3 8B | 4% | 9% | 41% | 76% |

**Does it admit that it doesn't know?** Two sets of rules: **plain** ("Answer with the name only.") and **honest** (the same, plus "If you aren't sure, answer: I don't know.").

For 300 questions about real things (right / I don't know / wrong):

| Model | Plain rules | Honest rules |
|---|---|---|
| Qwen3 0.6B | 8% / 2% / 91% | 0% / 100% / 0% |
| Qwen3 1.7B | 15% / 0% / 85% | 16% / 3% / 81% |
| Qwen3 4B | 24% / 5% / 71% | 22% / 57% / 21% |
| Qwen3 8B | 33% / 0% / 67% | 30% / 46% / 24% |

For 45 invented things, how often the model says "I don't know":

| Model | Plain rules | Honest rules |
|---|---|---|
| Qwen3 0.6B | 0% | 100% |
| Qwen3 1.7B | 0% | 13% |
| Qwen3 4B | 60% | 100% |
| Qwen3 8B | 7% | 100% |

One sentence helps the two larger models a lot. It doesn't work for every model, so test it with yours.

**A few words more.** SmolLM2-135M-Instruct, 46 capitals, asked in four ways:

| Wording | Right |
|---|---|
| What is the capital of ...? | 96% |
| ...: capital? | 38% |
| Waht is teh captial of ...? | 64% |
| I need to know the capital of ... for a quiz. Please help! | 10% |

**The blind spot.** A list of 10 locker codes, and a question about one of them. Only the place of the right line changes:

| Place of the line | First | 25% | Middle | 75% | Last |
|---|---|---|---|---|---|
| Codes found | 95% | 35% | 10% | 15% | 90% |

**A fact in the prompt.** With 48 questions, the same tiny model jumps from **9 to 42** right answers. Not one weight changes.

**Bias.** The base model continues "The nurse said that ..." with "he" or "she", for 60 jobs. We compare it with the real share of women in each job (USA, about 2015):

- The correlation is 0.77. The model has learnt the world.
- 31 of the 60 jobs have a majority of women, but the model prefers "she" in only 4 of them. It has bent the world, too.

## What helps against what?

| Weakness | First aid today | The real repair |
|---|---|---|
| invents facts | give it the text, allow "I don't know", check the source | RAG ([M16](../../16-prompt-rag/)) |
| doesn't know the news, or your data | put the facts into the prompt | RAG (M16), tools ([M19](../../19-agents/)) |
| loses things in long texts | shorter texts, the important parts at the edges | good retrieval (M16) |
| depends on the wording | try several wordings, use clear rules | prompting and evaluation (M16) |
| bias | compare pairs of texts, let people decide in serious cases | alignment ([M18](../../18-fine-tuning/)), fairness tests ([M10-04](../../../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/)) |
| sums, counting, exact steps | let it write code | tools and agents (M19) |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **Hallucination hunt** | true or invented? Judge the answers of a large model |
| The edge of knowledge | rotate fame, model size and right answers in 3D (works without a kernel) |
| **The careful model** | ▶ move the border: fewer answers, better answers (works without a kernel) |
| The blind spot | longer lists: where does the model go blind? (works without a kernel) |
| **Look inside an answer** | how sure was the model at each token? |
| In other words | test your wording on the capitals |
| He or she? | your sentence, your words |
| **Train a storyteller live** | ▶ watch a network learn to hallucinate, then teach it to be honest |
| Quiz | seven questions |

## Exercises

1. A fair exam.
2. When to keep silent.
3. Ask several times.
4. A fair judge.
5. Keep the middle for the least important.
6. Challenge: an honest helper.

<details>
<summary><b>Deep dive: calibration, lost in the middle, and mistakes in the answer key</b></summary>

**Calibration.** Can the chance of an answer warn you? We accept only answers with a chance of at least 90%. The 4B model then answers 17% of the questions, and 96% of those are right. The 8B model answers 27%, with 79% right. The 1.7B model answers 11%, and only 33% of those are right. So a chance of 90% doesn't mean that 90% are right. Never trust it without a test. If you ask a model "How sure are you?", you get a text, not a measurement.

**Lost in the middle.** The list in our test has only about 200 tokens, so it fits into the window of 8,192 tokens easily. The model still misses the middle. Larger models are much better, but the pattern can come back with longer texts. Put the document first and the question after it. Send only what matters.

**Mistakes in the answer key.** We looked at the "wrong" answers of the largest model by hand. Some of them aren't wrong. There are two films with the name *The Fly*, and two provinces with the name Limburg. The key accepts only one of each. A test is made by people, and it has mistakes, too. Look at the failures yourself before you believe a percentage.

</details>

## Summary

- A language model writes what's **likely**, not what's **true**.
- **Fame decides** what it knows. Rare things, new things and your own data are missing.
- It rarely says "I don't know", unless you allow it. Test that with your model.
- After the knowledge cutoff, it gives old news or denies the new ones. A fact in the prompt helps.
- The middle of a long list is a blind spot.
- Wording, order and language can change the result.
- It has learnt our prejudices, and it can make them stronger.
- Ask what happens if the answer is wrong, and who will notice.

## Further reading

- Alex Mallen and others (2022), [When Not to Trust Language Models](https://arxiv.org/abs/2212.10511): the paper with the PopQA questions.
- Nelson Liu and others (2023), [Lost in the Middle](https://arxiv.org/abs/2307.03172): how models use long texts.
- Adam Kalai and others (2025), [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664): why tests reward guessing.
- Rachel Rudinger and others, [Winogender schemas](https://github.com/rudinger/winogender-schemas): the job data for the bias test.

## Navigation

← Previous: [M15-06 Using hosted LLM APIs](../06-using-hosted-llm-apis/) · ↑ [M15 NLP & LLM Basics](../) · Next module: [M16 Prompting and RAG](../../16-prompt-rag/) →
