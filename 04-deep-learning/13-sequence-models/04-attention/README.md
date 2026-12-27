# Attention

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 4 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/04-attention/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/04-attention/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/04-attention/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/04-attention/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain the bottleneck of the first translation networks<br>• understand attention as a soft lookup with queries, keys and values<br>• write scaled dot-product attention in three lines<br>• train a network that reads dates in four languages<br>• read an attention map, and know its limits |
| **Before you start** | [M13-02 LSTM and GRU](../02-lstm-gru/) and [M02-02 The dot product](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All trainings together take one to two minutes |
| **Data** | made up by the notebook, no download |

## The picture

![Four attention maps for the 27th of December 2026 in English, German, French and Spanish. For the year, the network looks at the end of the text, for the month at the name of the month, for the day at the front.](images/where-it-looks.png)

*Nobody told the network where the year, the month and the day are. It has learned to look in the right place, in four languages.*

## Why it matters

Read a long sentence once, close the book, translate it. That's how the first translation networks worked, and they failed at long sentences. Attention opens the book again: for each word it writes, the network looks back at what matters now. This idea is the heart of every large language model.

## Intuition

You're in a library with a question. You don't read every book. You compare your question with the **labels** on the shelves, and take what's **in** the books that fit. If two shelves fit, you take something from both.

- your question is the **query**
- the labels are the **keys**
- the contents are the **values**

The difference to a real library: attention always takes a little from every shelf, and most from the one that fits best.

## Definitions

| Term | Meaning |
|---|---|
| seq2seq | a network that turns one sequence into another: encoder + decoder |
| encoder, decoder | the part that reads, and the part that writes |
| bottleneck | the whole text must fit into one memory of fixed size |
| query | a vector: what do I need now? |
| key | a vector per place: what is found here? |
| value | a vector per place: what do you get here? |
| attention weight | the share of a place; for each query, all shares add up to 1 |
| mask | places that must get no attention |
| attention map | the weights as a picture: who looks where? |
| catastrophic forgetting | learning new things and losing the old ones |

## The formula

$$\text{attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\mathsf T}}{\sqrt{d}}\right) V$$

**By hand:** one query and three places. The vectors have $d = 4$ numbers, so we divide by $\sqrt{4} = 2$. The query is (2, 0, 0, 2).

| Place | Key | Dot product | Divided by 2 | $e^{\text{score}}$ | Weight | Value | Weight · value |
|---|---|---|---|---|---|---|---|
| 1 | (2, 1, 0, 1) | 6 | 3 | 20.09 | 71% | 10 | 7.05 |
| 2 | (1, 0, 3, 1) | 4 | 2 | 7.39 | 26% | 20 | 5.19 |
| 3 | (0, 1, 1, 0) | 0 | 0 | 1.00 | 4% | 50 | 1.76 |
| **Sum** | | | | 28.48 | 100% | | **14.0** |

The answer, 14, is a mixture: mostly the value of place 1.

## A network that looks back

```mermaid
flowchart LR
    T["text: 27 december 2026"] --> R["reader (GRU)<br>one memory per sign"]
    R -- "keys and values" --> A(("attention"))
    W["writer (GRU)<br>its memory now"] -- "query: what do I need?" --> A
    A -- "mixture" --> N["next sign: 2026-1<b>2</b>"]
    W --> N
    N -- "input for the next step" --> W
```

## Results

**Copy a row of random letters** (trained with 1 to 20 letters, the same number of steps):

| Letters | Without attention | With attention |
|---|---|---|
| 4 | 95% right | 100% |
| 10 | 52% | 99% |
| 20 | 26% | 94% |
| 30 (longer than in the training) | 18% | 76% |

**Translate dates** from English, German, French and Spanish, for example *domingo, 27 de diciembre de 2026* → *2026-12-27*:

| Network | Completely right |
|---|---|
| without attention, 400 steps | 2% |
| without attention, twice the memory, 2,500 steps | 94% |
| **with attention, 400 steps** | **100%** |
| the same network with Italian dates, never taught | 65% |

![Left: a line chart. Without attention, the share of right letters falls from 100% at 2 letters to 26% at 20. With attention it stays above 90%. Right: an attention map for copying the words attention looks back, a clear diagonal.](images/open-the-book.png)

## What an attention map tells you

| It tells you | It doesn't tell you |
|---|---|
| where the network collects information | where this information came from: each memory has read its neighbours, too |
| which places got a large share | whether the answer would change without them |

In exercise 5, the network looks at the *e* of *december*, but the test shows that it needs the *c*.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Turn the query | an arrow in a circle of keys, and who gets the attention (works without a kernel) |
| The landscape of answers | rotate in 3D: from soft to hard lookup (works without a kernel) |
| Attention maps | dates in five languages (works without a kernel) |
| Watch attention being learned | step by step, from fog to a clear finger (works without a kernel) |
| Your own date | type a date, see the answer and the map |
| Be the query | three tasks with sliders and a mask |
| **Attention, live** | press ▶, change the date at any time, and watch the network learn where to look |
| Quiz | seven questions |

## Exercises

1. A softmax that survives large scores.
2. Nobody looks at empty places: the mask.
3. Attention from memory.
4. How many places are in use?
5. Test the explanation: which signs does the network really need?
6. Challenge: teach it Italian with 40 examples, without forgetting the rest.

<details>
<summary><b>Deep dive: why the square root of d?</b></summary>

Let the numbers in $q$ and $k$ be independent, with mean 0 and variance 1. Each product $q_i k_i$ has mean 0 and variance $E[q_i^2] \, E[k_i^2] = 1$. The dot product is the sum of $d$ such products:

$$\text{Var}(q \cdot k) = \sum_{i=1}^{d} \text{Var}(q_i k_i) = d.$$

So the scores are typically as large as $\sqrt{d}$. Divided by $\sqrt{d}$, their variance is 1 again, for every length.

Why do large scores harm? The derivative of the softmax $w = \text{softmax}(s)$ is

$$\frac{\partial w_i}{\partial s_j} = w_i \, (\delta_{ij} - w_j).$$

If one weight is nearly 1 and the others nearly 0, then every one of these products is nearly 0: for the winner $w_i (1 - w_i) \approx 0$, for the others $w_i \approx 0$. No gradient comes through, and the queries and keys stop learning.

**Another scoring rule:** the first attention (Bahdanau, 2014) used a small network, $v^{\mathsf T} \tanh(W q + U k)$, instead of the dot product. It works as well. But the dot product of all queries with all keys is one matrix product, and computers are extremely fast at that.

**An old relative:** the formula $\sum_i w_i(q) \, v_i$ with weights from a comparison of $q$ and $k_i$ was known in statistics in 1964 as kernel regression (Nadaraya and Watson): predict with a weighted average of similar examples. New in attention: what counts as similar is learned.

</details>

## Summary

- Without attention, every text must fit into one memory of fixed size.
- Attention is a soft lookup: compare a query with all keys, mix the values.
- Dot products, division by $\sqrt{d}$, softmax, mixture.
- The network learns by itself what to ask and where to look.
- A mask hides places: set their scores to a very negative number before the softmax.
- Attention maps are a hint, not a proof.

## Further reading

- Jay Alammar (2018), [Visualizing a neural machine translation model](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/): with animations.
- Chris Olah and Shan Carter (2016), [Attention and augmented recurrent neural networks](https://distill.pub/2016/augmented-rnns/): interactive figures.
- Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio (2014), [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473): the paper that brought attention to translation.
- Sarthak Jain and Byron Wallace (2019), [Attention is not explanation](https://arxiv.org/abs/1902.10186), and the answer by Sarah Wiegreffe and Yuval Pinter, [Attention is not not explanation](https://arxiv.org/abs/1908.04626).
- Dive into Deep Learning, [Attention mechanisms and transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html).

## Navigation

← Previous: [M13-03 Word embeddings](../03-word-embeddings/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-05 The Transformer architecture](../05-transformer-architecture/) →
