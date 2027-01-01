# Building a RAG pipeline

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 5 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/05-rag-pipeline/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/05-rag-pipeline/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/05-rag-pipeline/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/05-rag-pipeline/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • load PDFs and repair their text<br>• cut texts into chunks that remember their page<br>• search the chunks and build a prompt from them<br>• show the source of every answer<br>• find out which part of the pipeline makes the mistakes |
| **Before you start** | [M16-01 Prompt engineering basics](../01-prompt-engineering-basics/), [M16-03 Embeddings and semantic search](../03-embeddings-semantic-search/), [M16-04 Vector databases](../04-vector-databases/) |
| **Time** | about 60 minutes for the lesson, 2 hours for the exercises |
| **Compute** | any laptop with 4 GB of free memory, or Colab. The first time, there are 1.1 GB for the models, 11 MB for the PDFs and two packages |
| **Models and data** | all-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct (Apache 2.0). Five fact sheets of the [U.S. Geological Survey](https://pubs.usgs.gov/) (public domain), and 48 questions of our own |

## The picture

![Two charts about 48 questions. Left: right answers of the small model: 4 without documents, 41 with RAG when the program cites, 14 when the model should cite, 0 when the prompt also shows the example [2]. Right: with 1, 2, 4 and 8 chunks in the prompt, the answer is in the chunks for 30, 32, 44 and 45 questions, and the answer is right for 29, 30, 41 and 39.](images/rag-prompt-and-chunks.png)

*The same small model gets 4 questions right without documents and 41 with them. A wish for a source in the prompt destroys most of its answers, so the program does that job.*

## Why it matters

A language model knows nothing about your contracts, manuals or lecture notes. And it doesn't say so: it invents an answer that sounds right. **RAG** (*retrieval-augmented generation*) lets it look things up first. Your program searches your documents, puts the best passages into the prompt, and shows where the answer comes from. New documents need no training. They only have to be stored.

## Intuition

An exam with an open book. The student (the language model) isn't very clever, but reads well. A librarian (the search) brings four pages that could help. The student reads them and answers in one sentence. And somebody writes the page number next to the answer, so that the teacher can check it.

- If the librarian brings the wrong pages, the best student fails.
- If the librarian brings fifty pages, the student gets lost.
- If the student should also write the page number, a weak one gets confused. Let somebody else do it.

## Definitions

| Term | Meaning |
|---|---|
| RAG | search for passages, put them into the prompt, then generate the answer |
| chunk | a small piece of a document that is searched as one unit |
| overlap | the words that two neighbouring chunks share |
| retrieval | the search for the chunks that fit the question |
| grounding | tying an answer to given sources instead of the model's memory |
| citation | the place in the sources that proves the answer |
| search mistake, reading mistake | the answer isn't in the chunks; or it is, and the model still gets it wrong |
| OCR | text recognition for scanned pages, which contain only a picture |

## The pipeline

| Step | What happens | Typical mistake |
|---|---|---|
| load | PDF → text, page by page | nobody looks at the result |
| clean | join cut words, remove labels and garbage | useful lines are thrown away |
| chunk | pieces of about 120 words, whole sentences, some overlap | no page number, or pieces too long for the embedding model |
| embed, store | each chunk becomes a vector in the database | another model for the questions |
| retrieve | the four nearest chunks | too few, or too many |
| prompt, generate | rules + numbered chunks + question | an example that a small model copies |
| cite | the program finds the sentence behind the answer | believing the model's own citation |

## What we measured

48 questions about the five fact sheets, with the small model of the notebooks. First number: for how many questions is the answer **in the chunks**? Bold: how many **answers are right**?

| Words per chunk | 1 chunk | 2 chunks | 4 chunks | 8 chunks |
|---|---|---|---|---|
| 30 | 30 → **29** | 35 → **33** | 42 → **38** | 45 → **42** |
| 60 | 30 → **28** | 35 → **34** | 43 → **41** | 46 → **43** |
| 120 | 30 → **29** | 32 → **30** | 44 → **41** | 45 → **39** |
| 240 | 31 → **28** | 41 → **35** | 45 → **38** | 47 → **39** |

- Without documents, the same model gets 4 of 48.
- More chunks help the search, but they make the reading harder. With eight long chunks, the answer is in the prompt 47 times, and the model misses it 8 times.
- Differences of one or two questions are chance.

**A larger reader**, with the same four chunks (120 words each):

| Model | Without documents | With four chunks |
|---|---|---|
| Qwen2.5-0.5B (in the notebooks) | 4 of 48 | 41 of 48 |
| Qwen3-1.7B | 6 of 48 | 43 of 48 |
| Qwen3-4B | 10 of 48 | 44 of 48 |
| Qwen3-8B | 11 of 48 | 44 of 48 |

**Who cites?** When we asked the small model to name its source, its right answers fell from 41 to 14. With an example like `[2]` in the prompt, they fell to **0**: it copied the example and wrote nothing else. Our program, which looks for the fitting sentence afterwards, found a proving sentence for 37 of the 41 right answers.

<details>
<summary><b>Optional deep dive: what RAG does with the probabilities</b></summary>

A language model gives a probability for an answer $y$ to a question $q$. RAG adds passages $d$ that a search has found:

$$P(y \mid q) \approx \sum_{d \in \text{top-}k} P(d \mid q)\, P(y \mid q, d)$$

The original RAG paper (2020) really calculates this sum, and trains search and model together. The RAG that most people build today is simpler: it puts all $k$ passages into one prompt and lets the model read them at once:

$$P(y \mid q, d_1, \dots, d_k)$$

For a question with one right passage, the chance of a right answer splits into two parts:

$$P(\text{right}) \approx P(\text{passage found}) \cdot P(\text{right} \mid \text{passage found})$$

In our test, that's $\frac{44}{48} \cdot \frac{41}{44} = \frac{41}{48}$. The first part belongs to the search, the second one to the reader. Improve the smaller one first.

</details>

## Summary

- RAG = search, put the passages into the prompt, read, show the source.
- Look at the extracted text before you do anything else. PDFs are messy.
- Chunks must fit the embedding model, and remember their document and page.
- Measure the search alone. Then you know if the search or the reading makes the mistakes.
- Let the program show the source. And let it warn if a number of the answer is in no source.
- RAG makes inventions rarer, but it doesn't stop them.

## Further reading

- Patrick Lewis and others (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401): the paper that gave RAG its name.
- Nelson Liu and others (2023), [Lost in the Middle](https://arxiv.org/abs/2307.03172): why more text isn't always better.
- [pypdf documentation: extract text](https://pypdf.readthedocs.io/en/stable/user/extract-text.html): what's possible, and why PDFs are difficult.
- [Docling](https://github.com/docling-project/docling): an open tool for difficult PDFs with tables and scans.

## Navigation

← Previous: [M16-04 Vector databases](../04-vector-databases/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-06 Advanced RAG](../06-advanced-rag/) →
