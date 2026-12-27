# Building a tiny transformer in PyTorch

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 6 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn any text into thousands of small exams<br>• build a decoder-only transformer, a small relative of GPT, in about 30 lines<br>• check a model before you train it<br>• compare it honestly with simple counting<br>• let it write, with a cool or a hot head (temperature, top-k)<br>• find out what it finds hard |
| **Before you start** | [M13-05 The Transformer architecture](../05-transformer-architecture/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | a laptop trains for about two minutes, a graphics card for about 20 seconds |
| **Data** | [Tiny Shakespeare](https://github.com/karpathy/char-rnn), 1.1 million letters (public domain), collected by Andrej Karpathy |

## The picture

![Line chart: the loss of a tiny GPT falls from 4.2 to about 1.6 on the training text and 1.8 on new text within 1,000 steps. Dashed lines show counting one sign back and four signs back.](images/learning-to-guess.png)

*Learning to guess the next letter: after 200 steps, the tiny GPT passes counting pairs of letters. Counting four letters back is still a little better.*

## Why it matters

This is the moment when the pieces come together. You build a language model of the same kind as GPT and train it with Shakespeare's plays. Then it writes scenes of its own. It's a million times smaller than the large ones, but it works in the same way. "It predicts the next word" is no longer a phrase for you afterwards, but code that you've written.

## Intuition

Cover the end of a sentence with your hand: *The king is de…* You can guess what comes. To do that well, you need spelling, grammar, and in the end some knowledge about kings.

A language model plays only this game, millions of times. The text itself is the answer key: nobody has to label anything. And if you let the model play on with its own guesses, it writes.

## Definitions

| Term | Meaning |
|---|---|
| language model | gives a chance to every sign (or word) that could come next |
| token | the piece that a model reads: here one sign, in large models a piece of a word |
| vocabulary | all different tokens, here 65 |
| window (context length) | how many tokens the model can see at once, here 64 |
| decoder-only | a transformer with a causal mask and nothing else: the GPT family |
| temperature | the scores are divided by it: below 1 careful, above 1 daring |
| top-k | only the $k$ best tokens may be drawn |
| perplexity | $e^{\text{loss}}$: between how many equally likely tokens the model hesitates |
| scaling laws | the loss falls steadily with more weights, text and computing time |

## The formula

The loss is the average surprise about the tokens that really came. The temperature $T$ changes how the next token is drawn from the scores $s$:

$$\text{loss} = -\frac{1}{n} \sum_{k=1}^{n} \ln p(\text{token}_{k+1} \mid \text{token}_1, \dots, \text{token}_k) \qquad\qquad p_i = \frac{e^{s_i / T}}{\sum_j e^{s_j / T}}$$

**By hand:** three letters have the scores 2, 1 and 0.

| Temperature | Scores divided by $T$ | Chances |
|---|---|---|
| 0.5 (cool) | 4, 2, 0 | 87%, 12%, 2% |
| 1 | 2, 1, 0 | 67%, 24%, 9% |
| 2 (hot) | 1, 0.5, 0 | 51%, 31%, 19% |

The order never changes, only the distances.

**A check for every new model:** before the training, all 65 signs should be about equally likely. So the first loss must be near $\ln 65 = 4.17$. Ours: 4.18.

## How it learns, and how it writes

```mermaid
flowchart LR
    subgraph L["learning"]
        direction LR
        A["a piece of text"] --> B["tiny GPT"] --> C["scores for<br>every place"] --> D["compare with the<br>text, moved by one"] -- "slopes back" --> B
    end
    subgraph W["writing"]
        direction LR
        E["the text so far"] --> F["tiny GPT"] --> G["chances for<br>the next sign"] --> H["draw one"] -- "add it" --> E
    end
```

## Results

The loss on new text, a tenth of the plays that no method has seen (smaller is better):

| Method | Weights | Loss |
|---|---|---|
| guessing | – | 4.17 |
| counting, 1 sign back | – | 2.46 |
| counting, 4 signs back | – | 1.66 |
| counting, 8 signs back | – | 1.99 |
| tiny GPT, 1,000 steps | 0.8 million | about 1.8 |
| tiny GPT, 3,000 steps | 0.8 million | 1.55 |
| larger GPT, 2,500 steps (3 minutes on a graphics card) | 4.8 million | **1.45** |

![Line chart: the loss falls from 4.2 to about 1.6 on the training text and 1.8 on new text within 1,000 steps. It passes the line for counting one sign back after about 200 steps, and stays just above the line for counting four signs back.](images/learning-to-guess.png)

Simple counting beats our short training! But it can't get better: with longer pasts, it gets worse, because most of them occur only once. The transformer goes on learning. What the larger one writes:

> BENVOLIO:<br>
> Are you gone, sir?
>
> MERCUTIO:<br>
> Your majesty worship? I wish his state, you will.

![Bars for every letter of a line from a play. The bars for the first letters of words are often tall, those inside of words mostly small.](images/surprise-by-letter.png)

The first letter of a word is the hard one: 2.4 on average, against 1.6 inside of words.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| What comes next? | letter by letter, with the ten best guesses (works without a kernel) |
| The landscape of temperature | rotate in 3D (works without a kernel) |
| From noise to Shakespeare | the same model after more and more training (works without a kernel) |
| Where is it surprised? | hover over a scene (works without a kernel) |
| Let it write | your beginning, your temperature |
| You against the model | who guesses the next letter better? |
| **Watch it learn to write** | ▶ press play: training, test, backward pass and its own scenes, live |
| Quiz | seven questions |

## Exercises

1. Make the exams: X and Y.
2. What does a loss of 1.8 mean?
3. The temperature.
4. Only the best k.
5. Write a text, sign by sign.
6. Challenge: invent towns that don't exist, for eight countries.

<details>
<summary><b>Deep dive: guessing is compressing</b></summary>

A token with the chance $p$ can be stored with about $-\log_2 p$ bits ([M01-19](../../../01-math/01-statistics/19-entropy-cross-entropy-kl/)). So the loss, divided by $\ln 2$, is the number of bits per sign that a perfect coder with this model needs:

| Model | Loss | Bits per sign | 1 MB of text becomes |
|---|---|---|---|
| none: one byte per sign | | 8 | 1,000 kB |
| 65 equally likely signs | 4.17 | 6.0 | 753 kB |
| counting, 4 signs back | 1.66 | 2.4 | 299 kB |
| larger GPT | 1.45 | 2.1 | 261 kB |

To compress well, you must predict well, and to predict well, you must understand something about the text. In 1951, Claude Shannon let people guess the next letter, and estimated that English contains about one bit per letter.

One warning: you may only compare losses **per token** if both models use the same tokens. A model that reads pieces of words has a higher loss per token, and may still be far better. Divide by the number of letters to compare them.

</details>

## Summary

- A language model learns one thing: what comes next? The text itself contains the answers.
- Check the first loss and the mask before you train.
- Writing is a loop: ask for the chances, draw, add, repeat.
- The temperature sets how daring the model is. It never changes the order.
- Compare with counting before you're proud.
- Large language models use the same recipe, with a million times more of everything.

## Further reading

- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY): a video of two hours that inspired this lesson.
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT): the next step, a small program that can train a real GPT-2.
- Alec Radford and others (2019), [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): the GPT-2 paper.
- Jared Kaplan and others (2020), [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361).
- Claude Shannon (1951), [Prediction and entropy of printed English](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf).

## Navigation

← Previous: [M13-05 The Transformer architecture](../05-transformer-architecture/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-07 Vision transformers](../07-vision-transformers/) →
