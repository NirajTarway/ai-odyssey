# Recurrent Neural Networks

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 1 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/01-rnns/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/01-rnns/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/01-rnns/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/01-rnns/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why order matters<br>• build an RNN by hand, and with PyTorch<br>• handle sequences of different length<br>• watch a network change its mind while reading<br>• explain vanishing and exploding gradients<br>• let a network invent words |
| **Before you start** | [M11-06 Training loop](../../11-nn-foundations/06-training-loop-optimizers/), [M02-03 Matrices](../../../01-math/02-linear-algebra/03-matrices-matrix-multiplication/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All trainings together take about a minute |
| **Data** | [5,600 town names](../../../datasets/) from [GeoNames](https://www.geonames.org/) (CC BY 4.0) |

## The picture

![Left: the share of right answers grows with each training round, up to 72%, above the line for counting letters. Right: with the letters in their true order 71% are right, with scrambled letters only about 34%.](images/it-uses-the-order.png)

*An RNN reads letter by letter. If you mix up the letters, half of its knowledge is gone: it really uses the order.*

## Why it matters

Text, speech, music, heartbeats, prices: in all of them, the order carries the meaning, and the length varies. RNNs were the first networks that could deal with this. They ran translators and voice assistants for years. The ideas you meet here, a memory, guessing the next letter, temperature, are the same ones that you'll need for ChatGPT.

## Intuition

You read a novel word by word. You don't remember every word, but you carry a **summary in your head**, and each new word changes it a little. At the end, you can answer questions from that summary.

An RNN does the same: a list of numbers is its summary. And like you, it remembers the last page better than the first one.

## Definitions

| Term | Meaning |
|---|---|
| sequence | values whose order matters: letters, words, measurements |
| hidden state (memory) | the numbers that the network carries from step to step |
| unrolling | drawing one copy of the network per step, all with the same weights |
| backpropagation through time | the gradient travels back through all steps |
| vanishing gradient | on the way back, it shrinks until nothing is left |
| exploding gradient | it grows until the training breaks down |
| gradient clipping | shorten the gradient if it's too long |
| padding | filling up short sequences, so that all fit into one table |

## The formula

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$

$x_t$ is the input at step $t$, $h_{t-1}$ the old memory, $h_t$ the new one. The weights $W_x$, $W_h$ and $b$ are the same at every step.

**By hand,** with a memory of a single number: $W_x = 1$, $W_h = 0.5$, $b = 0$, and the inputs 1, 0, 0.

| Step | Input | Calculation | Memory |
|---|---|---|---|
| 1 | 1 | tanh(1 · 1 + 0.5 · 0) | 0.76 |
| 2 | 0 | tanh(1 · 0 + 0.5 · 0.76) | 0.36 |
| 3 | 0 | tanh(1 · 0 + 0.5 · 0.36) | 0.18 |

The 1 from the start is still there, but it fades with each step. That's the forgetting.

## Results

In which country is the town? 1,000 new names from eight countries (guessing: 13%):

| Method | Right |
|---|---|
| counting letters + logistic regression | 59% |
| RNN | about 71% |
| the same RNN, letters scrambled | 34% |
| counting groups of up to three letters | 79% |
| two GRUs, one reads backwards (challenge) | 79% |

Read the table twice: the RNN really uses the order. And a simple method with a good idea is hard to beat on a small dataset.

![Three heat maps of the opinion after each letter. "kitzingen" looks Japanese, then Turkish, and becomes German with the ending. "kanagawa" is Japanese nearly from the start. "santa maria" wanders between Italy, France, India and Brazil.](images/it-changes-its-mind.png)

And if the network guesses the next letter instead of the country, it invents towns: *kamigawa*, *takakuto*, *kozorsk*, *nova maulina*.

## The playground

| Section | What you do |
|---|---|
| Step through the network | the memory and the opinion, letter by letter (works without a kernel) |
| Paths through the memory | rotate 1,000 names in 3D (works without a kernel) |
| Vanish or explode | choose the size of the weights (works without a kernel) |
| The memory test | what was the first of 80 symbols? (works without a kernel) |
| Your town | type any name |
| The town factory | choose a country and some courage |
| **Backprop through time** | ▶ letter by letter forward, then the blame letter by letter back (works without a kernel) |
| **Train it live** | ▶ really trains an RNN, GRU or LSTM: type a name at any time |
| Quiz | seven questions |

## Exercises

1. An RNN in three lines.
2. Sequences of different length: padding and mask.
3. Two ways to sum up a sequence.
4. Gradient clipping by hand.
5. Forecast the sun: 300 years of sunspots.
6. Challenge: a better guesser.

## Four kinds of tasks

```mermaid
flowchart LR
    A["many → one<br>a name → its country<br>a review → good or bad"]
    B["one → many<br>a country → a new name<br>a photo → a description"]
    C["many → many, step by step<br>each word → noun, verb ...<br>each second → heartbeat normal?"]
    D["many → many, one after the other<br>an English sentence → a French one"]
```

<details>
<summary><b>Deep dive: why the gradient vanishes</b></summary>

How does the last memory $h_T$ depend on an early one, $h_k$? By the chain rule, it's a product over all steps in between:

$$\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T} \text{diag}\big(1 - h_t^2\big) \, W_h.$$

Take the length of both sides. With $\sigma$, the largest singular value of $W_h$ ([M02-08](../../../01-math/02-linear-algebra/08-svd-and-pca/)), and because $1 - h_t^2 \leq 1$:

$$\left\lVert \frac{\partial h_T}{\partial h_k} \right\rVert \leq \sigma^{\,T-k}.$$

- If $\sigma < 1$, the influence falls **at least** exponentially. Nothing can prevent the vanishing.
- If $\sigma > 1$, it **can** explode, but it doesn't have to: where the memory is close to 1 or −1, the factor $1 - h_t^2$ is nearly 0.

The gradient of the loss is the sum over all steps. The near steps don't vanish. So the training runs, the loss falls, and nothing warns you: the network just never learns what is far away.

</details>

## Summary

- An RNN reads piece by piece, and carries a memory from step to step.
- The same small formula and the same weights at every step: any length works.
- Use the memory after the last real step, not after the padding.
- Over long distances, gradients vanish or explode.
- Clipping stops the exploding. For the vanishing, you need the LSTM.
- A network that guesses the next letter can write.

## Further reading

- Andrej Karpathy (2015), [The unreasonable effectiveness of recurrent neural networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/): the classic article about RNNs that write.
- PyTorch, [Classifying names with a character-level RNN](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html).
- Dive into Deep Learning, [Recurrent neural networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html).
- Razvan Pascanu and others (2012), [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063).

## Navigation

← Previous: [M12-07 Visualising what CNNs learn](../../12-cnn-vision/07-visualizing-what-cnns-learn/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-02 LSTM and GRU](../02-lstm-gru/) →
