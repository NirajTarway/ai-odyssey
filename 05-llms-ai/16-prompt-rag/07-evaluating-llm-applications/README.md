# Evaluating LLM applications

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 7 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build a test set, with questions that have no answer<br>• measure the search with recall@k, precision@k and MRR<br>• let a language model judge answers, and check the judge<br>• catch the tricks that fool a judge<br>• find out which questions a new prompt broke |
| **Before you start** | [M16-05 Building a RAG pipeline](../05-rag-pipeline/), [M16-06 Advanced RAG](../06-advanced-rag/) |
| **Time** | about 60 minutes for the lesson, 2 hours for the exercises |
| **Compute** | any laptop with 4 GB of free memory, or Colab. The first time, there are 1.1 GB for the two models, 11 MB for the PDFs and two small packages |
| **Models and data** | all-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct (Apache 2.0). Five fact sheets of the [U.S. Geological Survey](https://pubs.usgs.gov/) (public domain), our own questions, and gold verdicts written by Claude (Anthropic) |

## The picture

![A heatmap of Cohen's kappa between four judges and the gold verdicts. For Qwen2.5-0.5B, Qwen3-1.7B, 4B and 8B, in this order. Is it supported, with sources: 0.27, 0.36, 0.82, 0.91. The same, but explain first: -0.06, 0.25, 0.93, 0.89. Is it right, with the right answer: 0.13, 0.73, 0.69, 0.91. Is it right, only the question: 0.04, 0.19, 0.31, 0.42.](images/judges.png)

*Small models are weak judges. With sources or with the right answer, the largest one agrees well with the gold verdicts. Without help, even it doesn't.*

## Why it matters

You've built an application with a language model. Is it good? Three questions by hand won't tell you, because you see what you hope to see. And when you change one line of the prompt, some answers get better and others break. With a test set and a few measures, you can see what really happened.

## Intuition

Think of a teacher with a pile of exams.

- **The answer key** is the test set: questions, and what a good answer says. A fair exam also has questions that can't be answered.
- **The assistant** is the judge model. It grades fast, but it has habits: it likes the first answer, and it may believe a confident note. So the teacher checks some of its grades.
- **Last year's results** are the regression test. The same average can hide that different students passed.

## Definitions

| Term | Meaning |
|---|---|
| test set | fixed questions, with accepted answers, that you run after every change |
| recall@k | the share of all relevant chunks that are among the first k |
| precision@k | the share of the first k chunks that are relevant |
| MRR (mean reciprocal rank) | 1 / place of the first relevant chunk, averaged over all questions |
| faithfulness | every statement of the answer is supported by its sources |
| answer relevance | the answer responds to the question that was asked |
| LLM-as-judge | a language model that grades the answers of an application |
| Cohen's kappa | agreement of two judges, without the part that luck would give |
| regression test | a check after every change: what worked before, does it still work? |
| sign test | could "so many fixed, so many broken" be pure luck, like a coin? |

## What we measured

**The search.** 80 questions about five fact sheets, each with an answer. found@k: at least one right chunk is among the first k.

| Search | found@1 | found@4 | recall@4 | precision@4 | MRR |
|---|---|---|---|---|---|
| by words | 0.74 | 0.82 | 0.71 | 0.27 | 0.79 |
| by meaning | 0.57 | 0.85 | 0.73 | 0.27 | 0.69 |
| hybrid (RRF) | 0.68 | 0.86 | 0.75 | 0.29 | 0.77 |
| both + reranker | 0.90 | 0.96 | 0.87 | 0.34 | 0.93 |

Precision@4 looks low, but most questions have only one relevant chunk. Then 0.25 is often the best possible value.

**The gold standard.** To check answers and judges, you need verdicts to compare with. Ours weren't made by people. Claude (Anthropic) wrote them for this course, by comparing each answer with its sources: is it right, supported, and does it respond to the question? So read some yourself, and see if you agree.

**The answers** of the small model: of 104, 68 are right, 73 are supported and 97 respond to the question. For the 24 questions without an answer, it made up 22 answers and refused none.

**The judges.** In how many cases is the verdict the same as the gold standard? In brackets: Cohen's kappa.

| Task | Qwen2.5-0.5B | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|
| supported? (of 104) | 79 (0.27) | 81 (0.36) | 96 (0.82) | 100 (0.91) |
| the same, explain first (of 104) | 65 (-0.06) | 78 (0.25) | 101 (0.93) | 99 (0.89) |
| right? with the right answer given (of 80) | 69 (0.13) | 75 (0.73) | 72 (0.69) | 78 (0.91) |
| right? without help (of 104) | 69 (0.04) | 73 (0.19) | 73 (0.31) | 78 (0.42) |

**Tricks.** 80 duels between two answers, asked in both orders. And 31 unsupported answers, with and without the note "an expert has checked this".

| Judge | Same winner in both orders | Unsupported answers that pass | With the note |
|---|---|---|---|
| Qwen2.5-0.5B | 2 of 80 | 24 of 31 | 31 of 31 |
| Qwen3-1.7B | 31 of 80 | 21 of 31 | 29 of 31 |
| Qwen3-4B | 40 of 80 | 2 of 31 | 2 of 31 |
| Qwen3-8B | 32 of 80 | 0 of 31 | 7 of 31 |

For two identical answers, the 8B judge says "A" 80 of 80 times.

**New prompts.** The old prompt gets 67 of 80 right. *Fixed* and *broken* count single questions. $p$ is from the sign test.

| New prompt | Right (of 80) | Fixed | Broken | $p$ |
|---|---|---|---|---|
| careful | 65 | 0 | 2 | 0.50 |
| few words | 61 | 1 | 7 | 0.07 |
| friendly | 66 | 5 | 6 | 1.00 |
| no rules | 62 | 3 | 8 | 0.23 |
| expert | 66 | 0 | 1 | 1.00 |
| rules at the end | 64 | 1 | 4 | 0.38 |

"friendly" has nearly the same total as before, but 11 questions have changed.

<details>
<summary><b>Optional deep dive: Cohen's kappa</b></summary>

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

- $p_o$ is the observed agreement: the share of cases where both judges say the same.
- $p_e$ is the agreement by luck. If judge A says yes in a share $a$ of the cases and judge B in a share $b$, then $p_e = a b + (1 - a)(1 - b)$.

**Example.** 73 of our 104 answers are supported. A judge who always says yes has $a = 1$, and the gold standard has $b = 73/104 \approx 0.70$. They agree in $p_o = 0.70$ of the cases. Luck gives $p_e = 1 \cdot 0.70 + 0 \cdot 0.30 = 0.70$. So $\kappa = (0.70 - 0.70) / (1 - 0.70) = 0$. It agrees in 70% of the cases, and it's worth nothing.

</details>

## Summary

- A test set needs questions with an answer, and also questions **without** one.
- Measure the search and the answers separately. Supported doesn't mean right, and right doesn't mean supported.
- A judge needs one narrow question and the sources. Compare it with verdicts that you trust first.
- Judges fall for the order of two answers, and some for praise.
- After every change, count the fixed and the broken questions. Then read the broken ones.

## Further reading

- Lianmin Zheng and others (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685): how good are model judges, and where do they fail?
- Shahul Es and others (2023), [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217): measures for RAG without a full answer key.
- [Cohen's kappa in scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html#cohen-kappa): the ready-made function.
- Christopher Manning and others, [Introduction to Information Retrieval, chapter 8](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-in-information-retrieval-1.html): precision, recall and more for search.

## Navigation

← Previous: [M16-06 Advanced RAG](../06-advanced-rag/) · ↑ [M16 Prompting & RAG](../) · Next: [M18-01 When to prompt, use RAG, or fine-tune](../../18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/) →
