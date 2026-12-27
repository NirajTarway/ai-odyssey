# LSTM and GRU

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 2 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/02-lstm-gru/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/02-lstm-gru/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/02-lstm-gru/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/02-lstm-gru/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain the three gates of an LSTM<br>• build an LSTM and a GRU by hand<br>• show why the memory survives over long distances<br>• train a network that judges film reviews<br>• see which words open the gates<br>• compare fairly with a simple method |
| **Before you start** | [M13-01 Recurrent neural networks](../01-rnns/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All trainings together take one to two minutes |
| **Data** | [8,530 sentences from film reviews](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes), Bo Pang and Lillian Lee (2005) |

## The picture

![Diagram of an LSTM. The cell runs straight through at the top. The forget gate multiplies it, the input gate adds to it, and the output gate decides what is shown as the new memory.](images/inside-an-lstm.png)

*The cell is a straight way through. Three gates decide what to keep, what to write, and what to show.*

## Why it matters

A plain RNN forgets the beginning before it reaches the end. The LSTM (1997) was the first network that could learn over long distances. It ran the speech recognition and the translators in our phones for years, and it's still used for sensors and forecasts. Its main idea, a free way for the information, is part of every large language model today.

## Intuition

A plain RNN copies its whole notebook again after each word. After fifty copies, not much is left of page one.

An LSTM keeps **one** notebook, and has three rules, one per gate: what do I erase? What do I write down? What do I use right now? Whatever isn't erased, stays.

## Definitions

| Term | Meaning |
|---|---|
| LSTM | long short-term memory: a recurrent network with a cell and three gates |
| cell | the second memory; what's written there stays until it's erased |
| gate | a small layer with a sigmoid: numbers between 0 (closed) and 1 (open) |
| forget gate | how much of the old cell is kept (1 = keep all) |
| input gate | how much of the new content is written |
| output gate | how much of the cell is shown as memory |
| GRU | gated recurrent unit: two gates, no separate cell, fewer weights |
| bidirectional | two readers, one from the left and one from the right |
| curriculum learning | from easy to hard examples |

## The formula

$$c_{\text{new}} = f \odot c + i \odot g \qquad\qquad h_{\text{new}} = o \odot \tanh(c_{\text{new}})$$

The gates $f$, $i$, $o$ are sigmoids, the new content $g$ is a tanh. All four look at the new word and the old memory. $\odot$ means: multiply place by place.

**By hand,** one step with a cell of a single number. The old cell is 2, the new content 0.5.

| Gates | Calculation | New cell |
|---|---|---|
| keep, don't write: $f = 1$, $i = 0$ | 1 · 2 + 0 · 0.5 | 2 |
| erase and write: $f = 0$, $i = 1$ | 0 · 2 + 1 · 0.5 | 0.5 |
| keep and add: $f = 1$, $i = 1$ | 1 · 2 + 1 · 0.5 | 2.5 |
| half and half: $f = 0.5$, $i = 0.5$ | 0.5 · 2 + 0.5 · 0.5 | 1.25 |

How long does it last? With the same gate $f$ at each step, $f^n$ is left after $n$ steps:

| Forget gate | after 10 steps | after 50 steps |
|---|---|---|
| 0.5 | 0.1% | 0% |
| 0.9 | 35% | 0.5% |
| 0.99 | 90% | 61% |
| 1 | 100% | 100% |

## Results

**The memory test:** which of the random symbols was the first? (8 kinds, trained with 1 to 40 symbols)

| Symbols | RNN | LSTM |
|---|---|---|
| 5 | 55% | 100% |
| 40 | 49% | 100% |
| 160 | 48% | 100% |

**Film reviews:** positive or negative? (1,066 new sentences)

| Method | Right |
|---|---|
| guessing | 50% |
| RNN | 67% |
| GRU | 75% |
| LSTM | 75% |
| counting words + logistic regression | 75% |

![Line chart over eight training rounds. The RNN climbs from 53% to 67%. The GRU and the LSTM climb from 58% to 75% and reach the dashed line for counting words.](images/gates-help-but.png)

Gates help a lot. But with a few thousand sentences, a network can't learn the language from nothing. That's what the [next lesson](../03-word-embeddings/) is about.

## Which one do I take?

```mermaid
flowchart TD
    A["Text or measurements in order"] --> B{"Little data?"}
    B -- yes --> C["Start simple: counting words, lags + trees"]
    B -- no --> D{"Is it text?"}
    D -- yes --> E["A pretrained transformer (M13-05, M15)"]
    D -- no --> F{"Small device, or an answer after each step?"}
    F -- yes --> G["GRU or LSTM"]
    F -- no --> H["Compare: LSTM, 1D CNN, transformer"]
```

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Step through an LSTM | the cell, the gates and the opinion, word by word (works without a kernel) |
| The landscape of forgetting | rotate: how much is left after n steps? (works without a kernel) |
| The memory test | practise with one length or with all? (works without a kernel) |
| Words and gates | which words open which gate? (works without a kernel) |
| Be the gate | four sliders, one task: keep the marked number |
| Your review | type a sentence and compare two networks |
| **The race, live** | ▶ trains an RNN and an LSTM side by side: who remembers the first symbol? |
| Quiz | seven questions |

## Exercises

1. Count the weights.
2. Keep, to begin with: the bias of the forget gate.
3. A GRU by hand.
4. Read in both directions.
5. Where is it surely wrong?
6. Challenge: remember and add up, over 50 steps.

<details>
<summary><b>Deep dive: the constant error carousel</b></summary>

Follow the straight way through the cell, from step $k$ to step $T$. In $c_t = f_t \odot c_{t-1} + i_t \odot g_t$, take the derivative along this way only:

$$\frac{\partial c_t}{\partial c_{t-1}} = \text{diag}(f_t) \quad\Rightarrow\quad \frac{\partial c_T}{\partial c_k} = \prod_{t=k+1}^{T} \text{diag}(f_t).$$

Compare with the plain RNN: there, each step brings a factor $\text{diag}(1 - h_t^2) \, W_h$, the same matrix again and again. Here, each step brings only the gate, and each place of the cell has its own. Where $f_t = 1$, the gradient passes unchanged.

(The gates themselves depend on $h_{t-1}$, and so on the cell. That gives further ways for the gradient. They can still vanish or explode, so clipping stays useful.)

The first LSTM of 1997 had **no** forget gate: the cell always kept everything. The authors called it the *constant error carousel*. Felix Gers and others added the forget gate in 1999, because the cells filled up in long texts without an end.

Compare with ResNet: $x_{l+1} = x_l + F(x_l)$ gives the derivative $I + F'(x_l)$. The same idea, over layers instead of steps. The transformer has it, too.

</details>

## Summary

- An LSTM has a second memory, the cell. What's written there stays.
- Three learned gates decide: what to erase, to write, and to show.
- The cell is changed by adding. So the gradient survives long distances.
- A GRU does nearly the same with two gates and fewer weights.
- Start the forget gate near "keep", and mix easy with hard examples.
- With little data, counting words is hard to beat.

## Further reading

- Christopher Olah (2015), [Understanding LSTM networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/): the classic explanation with pictures.
- Sepp Hochreiter and Jürgen Schmidhuber (1997), [Long short-term memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- Kyunghyun Cho and others (2014), [Learning phrase representations using RNN encoder-decoder](https://arxiv.org/abs/1406.1078): the paper with the GRU.
- Dive into Deep Learning, [Modern recurrent neural networks](https://d2l.ai/chapter_recurrent-modern/index.html).
- Maximilian Beck and others (2024), [xLSTM](https://arxiv.org/abs/2405.04517): a modern LSTM for language models, with Hochreiter among the authors.

## Navigation

← Previous: [M13-01 Recurrent neural networks](../01-rnns/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-03 Word embeddings](../03-word-embeddings/) →
