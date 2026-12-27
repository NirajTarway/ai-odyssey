# The Transformer architecture

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 5 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/05-transformer-architecture/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/05-transformer-architecture/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/05-transformer-architecture/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/05-transformer-architecture/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • let all words of a text look at each other: self-attention<br>• explain why positions must be added, and how waves do it<br>• build multi-head attention and a complete block, equal to PyTorch's<br>• show what each part is good for by removing it<br>• tell encoders and decoders apart, and use a causal mask |
| **Before you start** | [M13-04 Attention](../04-attention/) and [M11 Neural networks](../../11-nn-foundations/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The lesson trains for about three minutes, on a graphics card about one |
| **Data** | made up by the notebook, no download |

## The picture

![Diagram of a transformer block. A green line runs straight through. The first branch goes through a norm and self-attention, the second through a norm and the feed-forward part. Both results are added to the line.](images/collect-then-think.png)

*One block: first every word collects from all the others, then it thinks alone. Both results are only added to the free way.*

## Why it matters

ChatGPT, Claude, Gemini, translators, models for proteins and for pictures: they're all built from the same block. It was published in 2017 with a bold title: "Attention is all you need". If you understand this block, you understand the core of modern AI.

## Intuition

A round table with one seat per word. Each round (one *block*) has two parts:

1. **Ask around.** Everybody asks a question, looks at what the others offer, and collects what fits. All at the same time.
2. **Think alone.** Everybody works on their notes.

Nobody ever throws the old notes away: new ones are only **added**. After a few rounds, "it" knows that it means the trophy.

## Definitions

| Term | Meaning |
|---|---|
| self-attention | attention in which queries, keys and values come from the same text |
| positional encoding | a vector for each place, added to the word vector |
| head | one of several attentions that work side by side with a piece of the vectors |
| feed-forward part | two layers that work on each place alone |
| residual connection | the input is added to the output of a part |
| layer norm | bring the numbers of each place to mean 0 and spread 1 |
| block | attention + feed-forward, each with norm and residual |
| encoder | every place sees the whole text |
| decoder | every place sees only itself and the past |
| causal mask | the table that hides the future |
| cross-attention | queries from the decoder, keys and values from the encoder |

## The formula

$$x \leftarrow x + \text{attention}(\text{norm}(x)) \qquad\qquad x \leftarrow x + \text{feed-forward}(\text{norm}(x))$$

**By hand:** the address of place 3 with $d = 4$ numbers. Number $2i$ is $\sin(3 \cdot 10000^{-2i/4})$, number $2i + 1$ the cosine.

| $i$ | Speed | 3 · speed | Sine | Cosine |
|---|---|---|---|---|
| 0 (fast) | 1 | 3 | 0.14 | −0.99 |
| 1 (slow) | 0.01 | 0.03 | 0.03 | 1.00 |

So the address of place 3 is (0.14, −0.99, 0.03, 1.00).

**The shapes,** for 2 texts with 10 words, $d = 64$ and 4 heads:

| Step | Shape |
|---|---|
| words, with positions | (2, 10, 64) |
| queries, keys, values, cut into heads | (2, 4, 10, 16) |
| scores and weights | (2, 4, 10, 10) |
| mixture, heads joined | (2, 10, 64) |
| inside the feed-forward part | (2, 10, 256) |
| out of the block | (2, 10, 64), as it went in |

## The whole model

```mermaid
flowchart LR
    A["words"] --> B["embedding"] --> C["+ positions"] --> D
    subgraph D["block, repeated N times"]
        direction LR
        E["norm"] --> F["self-attention"] --> G["+ x"] --> H["norm"] --> I["feed-forward"] --> J["+ x"]
    end
    D --> K["norm"] --> L["one score per word<br>of the vocabulary"]
```

## Results: take one part away

Four blocks learn to sort 16 random letters, 400 training steps.

| Network | Letters right |
|---|---|
| complete | 100% |
| one head instead of four | 100% |
| no layer norm | 100% |
| no feed-forward part | 97% |
| **no positions** | **16%** |
| **no residual connections** | **15%** |

![Left: training curves. The complete network, the one with one head, the one without layer norm and the one without feed-forward climb to nearly 100%. Without positions or without residuals, the curve stays at about 15%. Right: the same as bars.](images/take-one-part-away.png)

Positions and residuals are vital here. The other parts show their worth in deeper networks and with real language. An honest small experiment can't show everything.

## Three families

| Family | Sees | Good for | Examples |
|---|---|---|---|
| encoder | the whole text | understanding: classify, search | BERT, ViT |
| decoder | the past | writing, and by now nearly everything | GPT, Claude, Llama |
| encoder + decoder | the decoder also looks at the encoder's text | translating, speech to text | the original of 2017, T5, Whisper |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Walk through a transformer | 14 stations with the shape of the table at each (works without a kernel) |
| The waves of the places | rotate the position table in 3D (works without a kernel) |
| 16 heads at work | look into every head of four blocks (works without a kernel) |
| Watch it learn to sort | from guessing to certainty (works without a kernel) |
| Build your own | choose the sizes, up to GPT-3 |
| Sort your letters | and find the limits of the network |
| **Train a transformer live** | ▶ really trains: watch its thoughts, its attention and the slopes in every block |
| Quiz | seven questions |

## Exercises

1. The address of a place.
2. How many weights has a block?
3. Cut into heads, and join again.
4. Two masks in one.
5. Repair a block with three mistakes.
6. Challenge: sort rows of any length.

<details>
<summary><b>Deep dive: why waves? A step is a rotation</b></summary>

Take one pair of numbers with the speed $\omega$. At place $p$, it's $(\sin \omega p, \cos \omega p)$. What is it $k$ places further? With the addition theorems:

$$\begin{pmatrix} \sin \omega (p + k) \\ \cos \omega (p + k) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin \omega p \\ \cos \omega p \end{pmatrix}.$$

The matrix depends only on the **distance** $k$, not on the place $p$. So a single matrix of the network can learn "look $k$ places back", and it works everywhere in the text.

The dot product of two addresses depends only on the distance, too:

$$\text{wave}(p) \cdot \text{wave}(q) = \sum_i \big( \sin \omega_i p \, \sin \omega_i q + \cos \omega_i p \, \cos \omega_i q \big) = \sum_i \cos \omega_i (p - q).$$

**RoPE** (rotary position embedding, 2021) takes this idea directly into the attention: it doesn't add anything, but rotates each pair of numbers in the queries and keys by the angle $\omega_i p$. Then the score of a query at place $p$ and a key at place $q$ depends on their contents and on $p - q$ only. Many current language models use it.

</details>

## Summary

- In self-attention, every word looks at every word, all at the same time.
- Attention alone knows no order: add positions.
- A block collects (attention), then thinks (feed-forward).
- Residual connections are the free way that makes deep stacks possible.
- Encoders see everything, decoders only the past.
- The number of attention weights grows with the square of the length.

## Further reading

- Ashish Vaswani and others (2017), [Attention is all you need](https://arxiv.org/abs/1706.03762): the original paper.
- Jay Alammar (2018), [The illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).
- Polo Club, [Transformer explainer](https://poloclub.github.io/transformer-explainer/): GPT-2 running in your browser, with every number visible.
- Harvard NLP, [The annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the paper as working code.
- Jianlin Su and others (2021), [RoFormer](https://arxiv.org/abs/2104.09864): the rotary positions.

## Navigation

← Previous: [M13-04 Attention](../04-attention/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-06 Building a tiny transformer](../06-tiny-transformer-pytorch/) →
