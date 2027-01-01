# Vector databases

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 4 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/04-vector-databases/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/04-vector-databases/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/04-vector-databases/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/04-vector-databases/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • say when comparing with everything is enough<br>• explain two shortcuts: drawers (IVF) and a network of neighbours (HNSW)<br>• measure the recall of an index<br>• use FAISS and Chroma<br>• filter by metadata, at the right moment |
| **Before you start** | [M16-03 Embeddings and semantic search](../03-embeddings-semantic-search/), [M09-01 K-means](../../../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson need about one minute, plus 90 MB of downloads and two packages the first time |
| **Model and data** | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0). Texts from the [Simple English Wikipedia](https://simple.wikipedia.org/) (CC BY-SA 4.0), shortened. Recorded results for all its 241,787 articles |

## The picture

![A chart of milliseconds per question against recall for 241,787 articles. The exact search needs 16 ms for a recall of 100%. The network (HNSW) reaches 69% in 0.12 ms, 89% in 0.24 ms, 97% in 0.8 ms and 99% in 2.8 ms. The drawers (IVF) reach 33% to 91% and need more time than the network for the same recall.](images/recall-against-time.png)

*The network finds 89% of the true neighbours about 70 times faster than the exact search. The last percents are the most expensive ones.*

## Why it matters

A search for meaning compares your question with every document. With 240 articles, nobody notices. A company has millions of documents, they change every day, and not everybody may see everything. A **vector database** finds the nearest texts fast, keeps them safe on disk, and obeys filters. Nearly every RAG system has one inside.

But it isn't always needed. This lesson also shows how far you get without one.

## Intuition

You look for a house in a strange city. There are three ways:

- **Exact search:** you ring at every door. You find the right house for sure, but it takes days.
- **Drawers (IVF):** the city has districts. You guess the best district, and ring only there. If the house is just across the border, you miss it.
- **Network (HNSW):** you ask somebody. They send you to a person who lives nearer. First you take the motorway, then the main road, then the lane. You ring at very few doors.

The last two are fast, but they may miss the best house. How often do they find it? That's the **recall**, and you have to measure it.

## Definitions

| Term | Meaning |
|---|---|
| exact search (flat) | compare the question with every vector; slow for large collections, never misses anything |
| approximate nearest neighbours (ANN) | a search that looks only at a part of the vectors, and may miss some neighbours |
| recall of an index | the share of the true nearest neighbours that the index finds |
| index | a structure that holds vectors and can search them |
| IVF | an index with drawers made by k-means; only the best drawers are opened (`nprobe`) |
| HNSW | an index with a network of neighbours in several layers; `efSearch` says how many places the walk remembers |
| vector database | stores vectors with ids, texts and metadata; it can add, change, delete, filter and save |
| metadata | facts about a text (source, date, rights) that you can filter by |

## What we measured

**All 241,787 articles of the Simple English Wikipedia**, and 1,000 questions from SQuAD. Each cell shows the time for one question on one processor core, and the recall: how many of the ten true nearest neighbours were found?

| Articles | Exact search | Network, 40 places | Network, 160 places | Drawers, 32 open |
|---|---|---|---|---|
| 2,000 | 0.09 ms, 100% | 0.07 ms, 96% | 0.21 ms, 100% | 0.04 ms, 87% |
| 10,000 | 0.51 ms, 100% | 0.12 ms, 94% | 0.45 ms, 99% | 0.13 ms, 85% |
| 50,000 | 4.27 ms, 100% | 0.19 ms, 91% | 0.62 ms, 98% | 0.22 ms, 83% |
| 241,787 | 16.08 ms, 100% | 0.24 ms, 89% | 0.80 ms, 97% | 0.42 ms, 82% |

- For 2,000 articles, the exact search is as fast as the network. An index brings nothing.
- For 241,787 articles, the network is about 70 times faster and finds 89%. For 97%, it's still 20 times faster.
- The recall falls when the collection grows. Measure it again from time to time.

**When should you filter?** We asked 96 questions, each limited to one topic, and wanted five results. "Take the best five, then filter" gave **nothing at all** for 72 questions. The filter inside the database always gave five.

<details>
<summary><b>Optional deep dive: why the walk is so short, and how vectors get small</b></summary>

**Layers.** Each vector gets a highest layer by chance. With $M$ links per vector, the chance to reach layer $l$ is about

$$P(\text{layer} \ge l) = M^{-l}$$

With $M = 16$, layer 1 holds about one of 16 vectors, layer 2 one of 256, and so on. So the number of layers grows only with the **logarithm** of the collection. On each layer, the walk needs only a few steps. That's why the time hardly grows.

**Distances.** For vectors of length 1, the squared straight-line distance is

$$|a-b|^2 = 2 - 2\cos(a,b)$$

So all three usual measures (cosine, inner product, l2) give the same order. The numbers are different, and some tools return distances, where small is good.

**Product quantization (PQ).** Cut each vector into 48 pieces of 8 numbers. For each place, k-means finds 256 typical pieces. Then store only the number of the nearest typical piece: one byte. 384 numbers with 4 bytes (1,536 bytes) become 48 bytes. In our test, the recall fell to 65%, so PQ is used to find candidates, which are then compared with the full vectors. With one byte per number (SQ8), a quarter of the memory was enough for a recall of 99%.

</details>

## Summary

- Exact search is simple, never misses anything, and is fast enough for some hundred thousand texts.
- Approximate search is much faster for large collections. Its price is the recall.
- IVF opens the best drawers. HNSW walks through a network from coarse to fine.
- FAISS is a library for indexes. Chroma is a small database: ids, texts, metadata, changes, saving.
- Chroma returns distances (small is good), and `add` silently ignores an id that already exists. Use `upsert` for changes.
- Filter inside the database, not afterwards.

## Further reading

- Yury Malkov and Dmitry Yashunin (2016), [Efficient and robust approximate nearest neighbor search using HNSW](https://arxiv.org/abs/1603.09320): the original paper.
- [FAISS wiki: guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index): from the people who make it.
- [Chroma documentation](https://docs.trychroma.com/): collections, queries and filters.
- [ANN Benchmarks](https://ann-benchmarks.com/): many indexes compared, recall against speed.
- [pgvector](https://github.com/pgvector/pgvector): vectors inside a PostgreSQL database.

## Navigation

← Previous: [M16-03 Embeddings and semantic search](../03-embeddings-semantic-search/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-05 Building a RAG pipeline](../05-rag-pipeline/) →
