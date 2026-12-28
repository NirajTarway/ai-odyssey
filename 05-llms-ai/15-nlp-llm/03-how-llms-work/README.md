# How large language models work

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 3 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/03-how-llms-work/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/03-how-llms-work/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/03-how-llms-work/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/03-how-llms-work/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read the chances of a language model for the next token<br>• turn guesses into writing<br>• measure a model with loss and perplexity<br>• explain pretraining, and use a scaling law<br>• teach a task with examples in the prompt<br>• tell a base model from an assistant |
| **Before you start** | [M15-02 Subword tokenizers](../02-subword-tokenizers-bpe-wordpiece/), [M13-06 Building a tiny transformer](../../../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **Time** | about 75 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The cells of the lesson take about two minutes, plus 880 MB of downloads the first time |
| **Models** | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), as base model and as assistant, and [Pythia](https://huggingface.co/EleutherAI/pythia-70m) with 14, 31 and 70 million weights (all Apache 2.0) |

## The picture

![Two charts of the same measurement for five models with 14 to 410 million weights. On the left, the part of the capitals that is right: 0% for the first four, then suddenly 70%. On the right, the log chance of the right capital: it climbs from about -10 to -7 before that, and to -2 at the end.](images/emergence.png)

*Counted as right or wrong, the ability seems to appear from nowhere. The chance of the right answer shows that the small models were already on their way.*

## Why it matters

A chat assistant writes poems, explains gravity and repairs programs. Yet its network was trained mostly on one dull task: guess the next piece of a text. If you know that, many riddles are solved: why it sounds so sure, why it sometimes invents things, why examples in your question help so much, and why it forgets you when the chat is closed.

## Intuition

Imagine somebody who has read a whole library, but has never left the room. You read them the beginning of a sentence, and they continue it. They do it so well that they need grammar, facts and some knowledge of people. But they only know what's written, and they always say what **sounds likely**.

That's a base model. An assistant is the same reader after a short course in good manners: when somebody asks, answer, and then stop.

## Definitions

| Term | Meaning |
|---|---|
| language model | gives every token of its vocabulary a chance to come next |
| surprise | $-\ln(p)$ of the token that really came next |
| loss | the average surprise over a text |
| perplexity | $e^{\text{loss}}$: between how many equally likely tokens does the model waver? |
| pretraining | guess the next token in a huge collection of texts |
| knowledge cutoff | the day on which that collection ended |
| scaling law | predicts the loss from the number of weights and tokens |
| in-context learning | pick up a task from examples in the prompt, without changing any weight |
| base model | the result of the pretraining: it continues texts |
| instruction tuning | a second training on good examples of questions and answers |
| test-time compute | computing time spent on thinking steps while the model answers |

## From a library to an assistant

```mermaid
flowchart LR
    A["a library<br>of texts"] --> B["pretraining:<br>guess the<br>next token"] --> C(["base model<br>continues"])
    C --> D["instruction tuning:<br>good answers"] --> E["preference training:<br>the better of<br>two answers"] --> F(["assistant<br>answers, then stops"])
```

And this is how both of them write:

```mermaid
flowchart LR
    T["text so far"] --> M["model"] --> P["a chance for<br>every token"] --> K["choose one"] --> N["add it<br>to the text"] --> T
```

## The formulas

**Loss and perplexity,** by hand: the right tokens had the chances 0.5, 0.25 and 0.125. The surprises are 0.69, 1.39 and 2.08. The loss is their average, 1.39, and the perplexity is $e^{1.39} = 4$.

**The scaling law** (Hoffmann and others, 2022):

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

- $N$: number of weights. $D$: number of tokens in the training.
- $E$: what's left even with endless weights and texts, because language is never fully predictable.
- The second part gets small with more weights, the third one with more text. $A$, $B$, $\alpha$ and $\beta$ are fitted to measurements.

**The price of a training** is about $C = 6 \cdot N \cdot D$ calculations.

## Results

**Bits per letter** on a new text, written for this lesson (smaller is better):

| Pythia 14M | Pythia 31M | Pythia 70M | SmolLM2 135M |
|---|---|---|---|
| 1.33 | 1.26 | 1.18 | **1.02** |

**Capitals of 45 countries,** with the same model and the same weights:

| No example in the prompt | Five examples |
|---|---|
| 18% | **98%** |

**Does the ability appear suddenly?** Capitals without examples, for the Pythia family:

| Weights | 14M | 31M | 70M | 160M | 410M |
|---|---|---|---|---|---|
| right answers | 0% | 0% | 0% | 0% | **70%** |
| typical chance of the right answer | 1 in 30,000 | 1 in 4,800 | 1 in 1,000 | 1 in 700 | 1 in 6 |

**The budget of GPT-3** ($3.2 \cdot 10^{23}$ calculations): the scaling law recommends 54 billion weights and 1.0 trillion tokens, instead of 175 billion weights and 0.3 trillion tokens.

**Steps before the answer,** Qwen3-0.6B on 100 school problems from GSM8K:

| How it answers | Tokens per problem | Right |
|---|---|---|
| at once: only the number | 7 | 6% |
| first the steps, then the number | about 250 | 57% (average of five runs, from 54% to 63%) |
| five times with steps, then the most frequent number | about 1,240 | **68%** |

## Which model for what?

| Your situation | Take |
|---|---|
| ask questions, give orders | an assistant, with its own chat form |
| train further on your own texts | the base model |
| continue a text, or compare how likely texts are | the base model |
| calculations and puzzles | a reasoning model, if you can wait and pay for it |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **A text grows** | ▶ guess, add, guess again (works without a kernel) |
| **A model grows up** | ▶ from random numbers to meaning (works without a kernel) |
| The mountain of losses | rotate size, reading and loss in 3D (works without a kernel) |
| **Your prompt** | the ten most likely next tokens, from three models |
| What surprises the model? | your text, coloured by surprise |
| **Beat the model** | guess the next token, 12 rounds |
| Plan a training | spend a budget on weights or on text |
| Base or assistant? | the same question for both |
| **Train one live** | ▶ a small model learns Shakespeare |
| Quiz | seven questions |

## Exercises

1. How unsure is the model?
2. Write the chat form by hand.
3. Let a base model take an exam.
4. Predict a larger model.
5. The best plan when text runs out.
6. Challenge: one prompt for four tasks.

In exercise 4, a line through four small models predicts a loss of 3.61 for a larger one. Measured: 3.47. In the challenge, five examples bring the base model from 0% to 91% of the answers.

<details>
<summary><b>Deep dive: where the 6 comes from, and why the best plan has about 20 tokens per weight</b></summary>

**The 6.** Each weight is used in one multiplication and one addition per token: 2 calculations for the forward pass. The backward pass needs about twice as many, 4. Together 6 per weight and token.

**The best plan.** With a fixed budget, $D = C / (6N)$. Put that into the law, and only $N$ is left. The loss is smallest where both parts pull equally hard:

$$\alpha \cdot \frac{A}{N^{\alpha}} = \beta \cdot \frac{B}{D^{\beta}}$$

Since $\alpha$ and $\beta$ are nearly equal (0.35 and 0.37), $N$ and $D$ grow almost in step. So their ratio stays nearly the same over a wide range: about 20 tokens per weight.

**Which numbers?** We use the constants of a later study (Besiroglu and others, 2024). It repeated the fit and found that the published constants of 2022 don't match the data well. The conclusion, about 20 tokens per weight, stayed.

**A limit of our own test.** The film reviews on which we measured Pythia are old and public. They may have been part of its training texts. That's why the comparison in the lesson uses a text of our own.

</details>

## Summary

- A language model gives each token a chance to come next. Writing means: choose, add, ask again.
- The loss is the average surprise, and the perplexity makes it readable.
- Pretraining teaches the frequent signs first, then grammar, then meaning.
- Scaling laws predict the loss, not the abilities.
- Examples in the prompt can teach a task without any training.
- A base model continues, an assistant answers. The assistant needs its own chat form.

## Further reading

- Andrej Karpathy, [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI): a long, calm video without any mathematics.
- Jay Alammar, [How GPT3 Works](https://jalammar.github.io/how-gpt3-works-visualizations-animations/): the same loop in animations.
- Stella Biderman and others (2023), [Pythia](https://arxiv.org/abs/2304.01373): the family with photos from its training.
- Jordan Hoffmann and others (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), and Tamay Besiroglu and others (2024), [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102).
- Jason Wei and others (2022), [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682), and the answer by Rylan Schaeffer and others (2023), [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004)
- Tom Brown and others (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165): the paper on GPT-3.

## Navigation

← Previous: [M15-02 Subword tokenizers](../02-subword-tokenizers-bpe-wordpiece/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-04 Temperature, top-k and top-p](../04-temperature-top-k-top-p/) →
