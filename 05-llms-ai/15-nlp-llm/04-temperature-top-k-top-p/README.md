# Decoding: temperature, top-k and top-p

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 4 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why "always the most likely token" writes badly<br>• draw the next token by lot<br>• sharpen and flatten chances with the temperature<br>• cut off unlikely tokens with top-k and top-p<br>• use a repetition penalty with care<br>• choose settings for facts, chats and stories |
| **Before you start** | [M15-03 How large language models work](../03-how-llms-work/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The cells of the lesson take about two minutes, plus 270 MB of downloads the first time |
| **Model** | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), the base model (Apache 2.0) |

## The picture

![A chart with the surprise per token to the right and the repeated part of the text upwards. Always the best token: two thirds repetition. With a rising temperature, the repetition falls to nearly zero, then the surprise shoots up. People, marked with a star, lie between a temperature of 0.9 and 1, close to top-p 0.95.](images/too-safe-too-wild.png)

*Too cold, and the text goes in circles. Too hot, and it falls apart. People write in the narrow range between.*

## Why it matters

A language model doesn't give you words. It gives you chances, and somebody has to choose. That choice decides whether the text is dull, lively or nonsense, with the very same model. Every AI service has these knobs, and many people turn them without knowing what they do.

## Intuition

Imagine a raffle for the next word. Each word has as many tickets as it's likely.

- **Greedy decoding** doesn't draw at all: the word with the most tickets always wins.
- **Sampling** draws a ticket.
- The **temperature** hands out the tickets anew. When it's cold, the favourites get even more. When it's hot, everybody gets nearly the same.
- **Top-k and top-p** send most of the guests home before the draw. Top-k keeps a fixed number of words. Top-p keeps as many as it takes to have, say, 90% of the tickets in the room.

## Definitions

| Term | Meaning |
|---|---|
| decoding | turning the chances of a model into text |
| greedy decoding | always take the most likely token (the same as temperature 0) |
| sampling | draw the next token by lot, with the chances of the model |
| temperature $T$ | all scores are divided by it before the softmax: below 1 sharper, above 1 flatter |
| top-k | only the $k$ most likely tokens take part |
| top-p, nucleus sampling | only the smallest group of top tokens with a total chance of at least $p$ takes part |
| min-p | only tokens with at least a certain fraction of the favourite's chance take part |
| repetition penalty | tokens that already stand in the text get a lower score |
| long tail | the thousands of tokens that are very unlikely alone, but not together |

## From scores to a token

```mermaid
flowchart LR
    S["scores"] --> R["repetition<br>penalty"] --> T["divide by the<br>temperature,<br>softmax"] --> K["top-k:<br>a fixed number"] --> P["top-p:<br>a fixed sum"] --> D["scale up<br>and draw"] --> N(["next token"])
```

## The formulas

**Temperature:**

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

- $z_i$: the score of token $i$. $T$: the temperature. $p_i$: its new chance.

By hand, with the scores 2, 1 and 0:

| | first | second | third |
|---|---|---|---|
| $T = 0.5$ | 87% | 12% | 2% |
| $T = 1$ | 67% | 24% | 9% |
| $T = 2$ | 51% | 31% | 19% |

**Top-k and top-p,** by hand, with the chances 50%, 30%, 15% and 5%:
- Top-k with $k = 2$ keeps 50 and 30. Scaled up: 62.5% and 37.5%.
- Top-p with $p = 0.9$ keeps 50, 30 and 15, together 95%. The token that crosses the border belongs to the group.

## Results

**How many tokens are needed for 90% of the chances?** One fixed number can't suit all prompts:

| Prompt | Tokens for 90% | The best 50 together |
|---|---|---|
| The opposite of hot is ... | 2 | 98% |
| Once upon a time, there was a little ... | 52 | 90% |
| She opened the door and saw a ... | 969 | 56% |
| My favourite animal is the ... | 1,511 | 39% |

**Which setting writes like people?** 40 film reviews, continued with 120 tokens each:

| Way of choosing | Surprise per token | Repeated part | Wild tokens (chance below 1 in 1,000) |
|---|---|---|---|
| **people** | **3.44** | **0.2%** | **14.3%** |
| always the best | 0.60 | 66.6% | 0.0% |
| T = 0.7 | 2.00 | 3.5% | 1.9% |
| T = 0.9 | 2.96 | 0.7% | 9.0% |
| T = 1 | 3.79 | 0.3% | 17.5% |
| T = 1.5 | 9.36 | 0.0% | 79.0% |
| top-k 50 | 2.49 | 0.9% | 0.5% |
| top-p 0.9 | 3.01 | 1.3% | 7.2% |
| **top-p 0.95** | 3.28 | 0.2% | 11.4% |

**Facts:** the capitals of 45 countries, with five examples in the prompt:

| Temperature | 0 | 0.5 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| drawn answers that are right | 98% | 94% | 84% | 51% | 16% |

**Longer answers:** 100 school problems from GSM8K, Qwen3-0.6B with written steps. "Vote": the most frequent of five answers.

| Temperature | One answer | After a vote of five |
|---|---|---|
| 0 | 52% | the same answer five times |
| 0.5 | 54% | **61%** |
| 1 | 48% | 59% |
| 1.5 | 17% | 24% |

## Which setting for what?

| Task | Setting |
|---|---|
| facts, extracting data, sorting texts into classes | T = 0 to 0.2 |
| program code | T = 0 to 0.3, no repetition penalty |
| chat, summaries, emails | T = 0.6 to 0.8, top-p 0.9 to 0.95 |
| stories, names, ideas | T = 0.8 to 1, top-p 0.95, several copies |
| several attempts with a vote | T = 0.5 to 0.8 |

Starting points, not laws. Try the recommendation of the model's makers first, and change one knob at a time.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **Turn up the heat** | ▶ four prompts from ice-cold to hot (works without a kernel) |
| The scissors | move top-p, and see who may take part (works without a kernel) |
| The landscape of choice | rotate temperature, top-p and the number of tokens in 3D (works without a kernel) |
| **The tree of possible texts** | click a branch, and walk into it (works without a kernel) |
| Like a person? | 25 ways of choosing on one map (works without a kernel) |
| **The mixing desk** | your prompt, all knobs, three texts |
| You draw the lots | write a text, token by token |
| **Guess the temperature** | a game with eight rounds |
| **Train one live** | ▶ which temperature does a model need while it learns? |
| Quiz | seven questions |

## Exercises

1. Draw lots.
2. Top-p.
3. The repetition penalty.
4. Which temperature suits a text?
5. From a wish to a temperature.
6. Challenge: lively, but without accidents.

In the challenge, a temperature of 0.9 alone brings 8.4% wild tokens. With a firm fence (top-k 50) and more heat inside it (T = 1.3), it's 1.0%, and the text is livelier.

<details>
<summary><b>Deep dive: what the temperature does to the chances, beam search, and why T = 1 is special</b></summary>

**A power of the chances.** Dividing the scores by $T$ is the same as raising each chance to the power $1/T$, and scaling again:

$$p_i(T) = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}$$

At $T = 0.5$, all chances are squared. If the favourite was 3 times as likely as the second, it's now 9 times as likely. This also shows why the order never changes.

**Why T = 1 is special.** The training minimises the loss at exactly this temperature. So the chances at $T = 1$ are the honest opinion of the model. On our office story, 1.0 gives the smallest loss, too. Lower temperatures aren't "more correct". They make up for mistakes that add up while the model reads its own text.

**Beam search** doesn't take the best token at each step. It looks for the most likely **whole text**, by following several beginnings at the same time. For translations, that helps. For open texts, it's worse than you'd think: with three beams, 67% of our reviews were repetition. The most likely text simply isn't what people write.

**Which numbers are exact?** The capitals are calculated from the chances, without any luck. The reviews are single draws with one seed: 40 texts per setting. Small differences between neighbours, such as T = 0.8 and top-k 50, mean nothing.

</details>

## Summary

- A language model gives chances, and decoding turns them into text.
- Always the favourite: fine for short facts, circles in long texts.
- Drawing lots brings life, and the long tail brings accidents.
- The temperature sharpens or flattens the chances. It never changes their order.
- Top-k keeps a fixed number of tokens. Top-p adapts to how sure the model is.
- A temperature from 0.9 to 1, or a top-p from 0.9 to 0.95, came closest to people. For facts, keep it cool.
- No knob adds knowledge. If the favourite is wrong, temperature 0 is reliably wrong.

## Further reading

- Ari Holtzman and others (2019), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): the paper on top-p, with the comparison to human texts.
- Patrick von Platen, [How to generate text](https://huggingface.co/blog/how-to-generate): greedy, beam search, top-k and top-p in code.
- Angela Fan and others (2018), [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833): top-k for stories.
- Hugging Face, [Generation strategies](https://huggingface.co/docs/transformers/generation_strategies): the knobs of the library.
- Minh Nhat Nguyen and others (2024), [Turning Up the Heat: Min-p Sampling](https://arxiv.org/abs/2407.01082).
- Xuezhi Wang and others (2022), [Self-Consistency](https://arxiv.org/abs/2203.11171): several attempts and a vote.

## Navigation

← Previous: [M15-03 How large language models work](../03-how-llms-work/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-05 Running LLMs locally](../05-running-llms-locally/) →
