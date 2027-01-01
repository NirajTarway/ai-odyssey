# Advanced RAG

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 6 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/06-advanced-rag/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/06-advanced-rag/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/06-advanced-rag/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/06-advanced-rag/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • search by words and by meaning at once<br>• let a reranker read the best candidates again<br>• choose chunk size, overlap and the number of chunks with numbers<br>• turn follow-up questions into complete ones<br>• refuse questions that your documents don't answer |
| **Before you start** | [M16-03 Embeddings and semantic search](../03-embeddings-semantic-search/), [M16-05 Building a RAG pipeline](../05-rag-pipeline/) |
| **Time** | about 60 minutes for the lesson, 2 hours for the exercises |
| **Compute** | any laptop with 4 GB of free memory, or Colab. The first time, there are 1.2 GB for the models, 11 MB for the PDFs and two small packages |
| **Models and data** | all-MiniLM-L6-v2, ms-marco-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct (Apache 2.0). Five fact sheets of the [U.S. Geological Survey](https://pubs.usgs.gov/) (public domain), and 120 questions of our own |

## The picture

![Two bar charts about 80 questions in three groups: plain, codes and everyday words. Left, right chunk in first place, of all 80: by words 59, by meaning 46, hybrid 54, both with reranker 72. With codes, the words get 10 of 12 and the meaning 4; with everyday words, it's 8 and 12 of 20. Right, among the first four: 66, 68, 69 and 77.](images/four-searches.png)

*Words and meaning fail at different questions. Combining the two lists is only a compromise. The reranker, which reads question and chunk together, wins in every group.*

## Why it matters

A simple RAG pipeline answers simple questions. Real people type product codes, use other words than your documents, ask "and how high was it there?", and want to know things that are in none of your files. Each of these needs its own repair. This lesson shows the five most useful ones, and measures what each one really brings.

## Intuition

You look for a passage in a library, and you have two helpers.

- **The word hunter** (BM25) runs through the shelves and looks for your exact words. Perfect for "PBFZ", useless if the book says "automobile" and you said "car".
- **The dreamer** (embeddings) has a feeling for the subject. It finds the car book, but it only shrugs at "PBFZ".
- **The careful reader** (reranker) is slow. So the two helpers each bring ten passages, and the careful reader reads only these, with your question in mind.

And before all that, somebody should ask you: "Where do you mean by *there*?" That's query rewriting.

## Definitions

| Term | Meaning |
|---|---|
| BM25 | a classic word search: rare words count more, repetition helps less and less, long texts get no gift |
| hybrid search | a search by words and a search by meaning, combined |
| reciprocal rank fusion (RRF) | combining rankings by place: each list gives 1 / (60 + place) points |
| reranker (cross-encoder) | a model that reads question and passage together and gives one score |
| candidate pool | the passages that the fast searches hand to the reranker |
| query rewriting | turning a question into a better one before the search |
| HyDE | searching with an invented answer, because it sounds like the documents |
| near miss | a question whose subject is in the documents, but not its answer |

## What we measured

80 questions about five fact sheets, 157 chunks of about 120 words. Bold: the right chunk is in **first place**. Second number: it's among the first four.

| Search | Plain (48) | Codes (12) | Everyday words (20) | All (80) |
|---|---|---|---|---|
| by words (BM25) | **41** / 45 | **10** / 12 | **8** / 9 | **59** / 66 |
| by meaning | **30** / 44 | **4** / 8 | **12** / 16 | **46** / 68 |
| hybrid (RRF) | **37** / 45 | **8** / 12 | **9** / 12 | **54** / 69 |
| both + reranker | **47** / 48 | **11** / 12 | **14** / 17 | **72** / 77 |

- Words and meaning fail at **different** questions.
- The fusion is a safe compromise, but it isn't the winner. Measure it before you believe in it.
- The reranker wins in every group. It reads 15 candidates per question.

**How many chunks, and how long?** With the reranker. First number: the answer is in the prompt. Bold: the **answer** of the small model is right. Both of 80.

| Words per chunk | 1 chunk | 2 chunks | 4 chunks | 8 chunks |
|---|---|---|---|---|
| 30 | 61 → **59** | 67 → **61** | 70 → **60** | 74 → **65** |
| 60 | 62 → **60** | 64 → **60** | 73 → **61** | 75 → **64** |
| 120 | 72 → **65** | 74 → **67** | 77 → **62** | 78 → **60** |
| 240 | 69 → **61** | 73 → **59** | 78 → **62** | 80 → **60** |

With eight long chunks, the answer is **always** in the prompt, and the small model still misses a quarter of them. Two good chunks are better than eight.

**Different readers.** Right answers of 80, and refused questions without an answer:

| Model | Search by meaning | Both + reranker | With the careful rule | Refuses far questions | Refuses near misses |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (in the notebooks), 2 chunks | 50 | 67 | 65 | 7 of 12 | 3 of 12 |
| Qwen3-1.7B, 4 chunks | 65 | 72 | 72 | 12 of 12 | 8 of 12 |
| Qwen3-4B, 4 chunks | 68 | 76 | 75 | 12 of 12 | 12 of 12 |
| Qwen3-8B, 4 chunks | 68 | 75 | 75 | 12 of 12 | 12 of 12 |

The careful rule says: "If the sources don't contain the answer, write: I don't know." The two refusal columns are with this rule.

**Follow-up questions** ("How high was the wave there?"), right chunk in first place by meaning: alone 4 of 16, rewritten by the small model 13 of 16.

<details>
<summary><b>Optional deep dive: the BM25 formula</b></summary>

For a question $q$ and a document $d$:

$$\text{score}(q, d) = \sum_{w \in q} \ln\left(1 + \frac{N - n_w + 0.5}{n_w + 0.5}\right) \cdot \frac{f_{w,d} \, (k_1 + 1)}{f_{w,d} + k_1 \left(1 - b + b \, \frac{L_d}{L_{\text{mean}}}\right)}$$

- $N$ is the number of documents, and $n_w$ the number of documents with the word $w$. So the first part is large for rare words.
- $f_{w,d}$ is how often the word comes in $d$. The fraction can never become larger than $k_1 + 1$, however often you repeat the word.
- $L_d$ is the length of the document. $b$ decides how much it counts: 0 means not at all.

Usual values are $k_1$ = 1.2 to 2 and $b$ = 0.75. You write this function yourself in the exercises.

</details>

## Summary

- Search by words **and** by meaning. Each one is blind where the other one sees.
- A reranker is the best repair for little work. Fill its pool from both searches.
- Fewer, better chunks help a small model more than many chunks.
- Rewrite follow-up questions before you search.
- Refuse with a limit for far questions and a careful rule for near misses. Both also cost good answers.
- Measure every step with your own questions. Keep only what helps.

## Further reading

- Stephen Robertson and Hugo Zaragoza (2009), [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf): where the formula comes from.
- Gordon Cormack and others (2009), [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf): two pages, and the origin of the 60.
- Luyu Gao and others (2022), [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496): the HyDE paper.
- [Sentence Transformers: Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html): the two-step search, with more models.

## Navigation

← Previous: [M16-05 Building a RAG pipeline](../05-rag-pipeline/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-07 Evaluating LLM applications](../07-evaluating-llm-applications/) →
