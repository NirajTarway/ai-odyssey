# Embeddings and semantic search

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 3 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn a text into a vector with an embedding model<br>• compare meanings with the cosine similarity<br>• build a search engine that looks for meaning<br>• compare it fairly with a search for words<br>• set a limit for "nothing found", and know what embeddings miss |
| **Before you start** | [M02-02 Dot product, norms and angles](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/), [M06-03 Bag of words and TF-IDF](../../../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/), [M13-03 Word embeddings](../../../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson need about one minute, plus 90 MB of downloads the first time |
| **Model and data** | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0), recorded results from [BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT) and [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache 2.0). Texts from the [Simple English Wikipedia](https://simple.wikipedia.org/) (CC BY-SA 4.0), shortened |

## The picture

![A bar chart comparing a search for words (TF-IDF) with a search by meaning (embeddings). For 48 questions with the same words as the article, TF-IDF puts the right article in first place 46 times and among the first five 48 times, and embeddings 40 and 48 times. For 48 questions with other words, TF-IDF gets 0 and 0, and embeddings 18 and 37.](images/words-or-meaning.png)

*With the same words, counting words works very well. With other words, only the search by meaning finds the article.*

## Why it matters

You remember a text, but not its words. You type "I lie awake all night", and the article says "cannot sleep". A search for words finds no match for "awake". A search for **meaning** can still find it. This is also the first half of RAG, where a language model answers questions about your own documents.

## Intuition

Think of a good librarian. She doesn't shelve books by their first letter. She shelves them by **topic**.

- Books about sleep stand next to books about dreams.
- Books about rivers stand far away from books about money.
- You ask a question in your own words. She walks to the right shelf and takes the books that stand nearest.

An embedding model does the same with numbers. Each text gets a place. Texts with a similar meaning get places close to each other. A question gets a place too, and we look at its neighbours.

The picture has one limit. The librarian says "we don't have that". A search for meaning doesn't. It always finds a nearest text, even if it's far away.

## Definitions

| Term | Meaning |
|---|---|
| embedding | a list of numbers (a vector) that stands for a word or a text |
| embedding model | a model that turns a text into a vector; ours gives 384 numbers |
| mean pooling | take the average of all token vectors, to get one vector for the whole text |
| cosine similarity | how closely two vectors point in the same direction; 1 means the same direction |
| semantic search | search by meaning: find the documents whose vectors are nearest to the question's vector |
| BM25 | the standard search by words: rare words count more, repeats count less and less, long texts get no advantage |
| contrastive learning | training with pairs: partners move together, all others move apart |

## What we measured

**Who finds the right article among the first five?** Our own two tests have 48 questions each: with the words of the article ("same words"), and with other words. The language tests ask in another language about English articles, with only 12 questions each. SQuAD has 2,000 questions about Wikipedia paragraphs. NFCorpus has 323 health questions about scientific summaries. TF-IDF and BM25 search for words. The other four are embedding models.

| Search | Same words | Other words | SQuAD | NFCorpus | German | Spanish | French | Hindi |
|---|---|---|---|---|---|---|---|---|
| TF-IDF | 100% | 0% | 83% | 60% | 8% | 0% | 8% | 0% |
| BM25 | 100% | 0% | 91% | 64% | 8% | 0% | 8% | 0% |
| MiniLM | 100% | 77% | 87% | 64% | 25% | 33% | 17% | 8% |
| BGE small | 100% | 71% | 90% | 65% | 17% | 42% | 17% | 0% |
| E5 multilingual | 100% | 50% | 94% | 62% | 83% | 92% | 92% | 92% |
| Qwen3 0.6B | 100% | 67% | 93% | 68% | 92% | 100% | 100% | 92% |

With so few questions, small differences may be luck, above all in the language tests.

**Every model has its own scale.** The similarity of the best article, as the middle value (median), for 96 questions with an article and 24 questions without one.

| Model | With an article | Without an article |
|---|---|---|
| MiniLM | 0.49 | 0.18 |
| BGE small | 0.66 | 0.51 |
| E5 multilingual | 0.85 | 0.80 |
| Qwen3 0.6B | 0.48 | 0.24 |

So don't copy a limit for "nothing found" from one model to another. Measure it on your own questions.

<details>
<summary><b>Optional deep dive: cosine, distance and the loss</b></summary>

**Why the cosine and not the distance?** Our vectors all have the length 1. Then the squared distance is

$$|a-b|^2 = |a|^2 + |b|^2 - 2\,a\cdot b = 2 - 2\cos(a,b)$$

A larger cosine always means a smaller distance. So both give **the same order** of results. We use the cosine, because for these vectors it's just a dot product.

**How does a model learn?** Take a group of pairs, for example questions and their answers. For each question, its own answer should be the nearest of all answers in the group. The other answers are free wrong examples. This is the cross-entropy of a classification, where the "classes" are the answers:

$$L = -\frac{1}{n}\sum_{i=1}^{n} \log \frac{\exp(a_i\cdot b_i/\tau)}{\sum_{j=1}^{n}\exp(a_i\cdot b_j/\tau)}$$

Here $a_i$ and $b_i$ are the vectors of pair number $i$, and $n$ is the number of pairs in the group. The number $\tau$ is called the temperature. The smaller it is, the harder the model is punished for a stranger that comes near. Backpropagation then changes the weights: partners move together, strangers move apart.

**Why do details get lost?** One vector has a fixed number of values, for three words and for three hundred. It's the average over all tokens, so a single small word like "not" can change it only a little. Two error codes that differ in one digit look almost the same. And our model reads at most 256 tokens. The rest is cut off without a warning. So cut long texts into pieces, and use a search for words for codes and names.

</details>

## Summary

- An embedding model turns a text into a vector. Similar meanings get similar directions.
- Semantic search: embed all documents once, embed the question, take the largest cosine similarities.
- With other words, word search found nothing in our test. The embedding models found from half to three quarters of the articles among the first five.
- With the same words, word search is as good or better in our test.
- There's always a nearest document. Measure a limit for "nothing found" for each model.
- Negations, codes, numbers, word order and the end of long texts can get lost.

## Further reading

- Nils Reimers and Iryna Gurevych (2019), [Sentence-BERT](https://arxiv.org/abs/1908.10084): how to get good sentence embeddings from a transformer.
- Nandan Thakur and others (2021), [BEIR](https://arxiv.org/abs/2104.08663): many search tests, where BM25 is hard to beat.
- [Sentence Transformers: semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html): the library of this lesson.
- Jay Alammar, [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/): how words become vectors, in pictures.
- Lilian Weng, [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/): the losses in detail (advanced).
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard): compare embedding models on many tasks.

## Navigation

← Previous: [M16-02 Advanced prompting techniques](../02-advanced-prompting-techniques/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-04 Vector databases](../04-vector-databases/) →
