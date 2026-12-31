# Running LLMs locally

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 5 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/05-running-llms-locally/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/05-running-llms-locally/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/05-running-llms-locally/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/05-running-llms-locally/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • calculate how much memory a model needs<br>• run a model with transformers, or with Ollama<br>• chat with a local model from Python<br>• squeeze a model to 4 bits per weight, with your own code<br>• explain what limits the speed<br>• choose a model for your own computer |
| **Before you start** | [M15-03 How large language models work](../03-how-llms-work/), [M15-04 Temperature, top-k and top-p](../04-temperature-top-k-top-p/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson take about two minutes, plus 270 MB of downloads the first time. Ollama is optional |
| **Models** | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) in the notebooks, [Qwen3](https://ollama.com/library/qwen3) in Ollama (both Apache 2.0) |

## The picture

![A chart with the bits per weight to the right, from 8 down to 2, and the loss upwards. With one ruler for a whole table, the loss shoots up at 5 bits. With a ruler for every 32 weights, it stays flat down to 4 bits, and then shoots up, too.](images/the-cliff.png)

*Fewer bits cost nearly nothing, down to about 4. Then comes a cliff.*

## Why it matters

You don't need a data centre to use a language model. A normal laptop can run one: free of charge, without the internet, and without sending your texts to anybody. You only have to know which model fits, and how to talk to it.

## Intuition

A model is a long list of numbers. To write one token, the computer reads the **whole** list once. So two things matter: does the list fit into the memory, and how fast can the memory be read?

**Squeezing** makes the list shorter. Imagine measuring all weights again, but with a ruler that has only 15 marks. If one ruler must serve millions of weights, a single giant makes the marks far too coarse. So every 32 neighbours get their own small ruler. The numbers move a little, and the model hardly notices, until there are too few marks. Then it falls off a cliff.

## Definitions

| Term | Meaning |
|---|---|
| local model | a model that runs on your own computer |
| quantization | storing the weights with fewer bits: whole numbers on a coarse ruler |
| step (scale) | the distance between two marks of the ruler |
| block | a few neighbouring weights that share a step, for example 32 |
| GGUF | a common file format for squeezed models |
| Q4_K_M | about 4 bits, careful rulers in groups, medium size: the usual choice (about 4.9 bits per weight) |
| Ollama | a program that keeps a squeezed model ready, and answers all your other programs |
| server, port | a program that waits for requests, and the number of its "door" |
| chat template | turns a list of messages into the one text that the model reads |
| KV cache | the notes of the model on every token so far. They need memory, too |
| context window (`num_ctx`) | how many tokens the model may keep in view |
| quantization-aware training | the model already practises with squeezed weights |

## How your program talks to the model

```mermaid
flowchart LR
    P["your program<br>keeps the whole<br>conversation"] -->|"all messages"| S["server<br>(Ollama, port 11434)"]
    S --> T["chat template:<br>one long text"] --> M["model<br>(squeezed weights)"]
    M -->|"token by token"| S
    S -->|"answer"| P
```

## The formulas

**Memory for the weights:**

$$\text{gigabytes} = \text{billions of weights} \times \frac{\text{bits}}{8}$$

By hand: 8 billion weights with 16 bits are 16 GB. With 5 bits: 5 GB.

**Squeezing a block** of weights $w$ to $b$ bits:

$$s = \frac{\max |w|}{2^{b-1} - 1}, \qquad q = \text{round}\left(\frac{w}{s}\right), \qquad w \approx s \cdot q$$

- $s$: the step. $q$: the whole numbers that are stored.

By hand, with 4 bits: 0.10, −0.35, 0.70, 0.22. The step is 0.70 / 7 = 0.1. Stored: 1, −4, 7, 2. Back: 0.1, −0.4, 0.7, 0.2.

**Memory for the notes:** tokens × layers × heads × size of a head × 2 (key and value) × 2 bytes. For Qwen3-4B, 32,768 tokens need 4.8 GB, more than the squeezed model itself.

**Speed:** tokens per second ≤ gigabytes per second of the memory / gigabytes of the model.

## Which model fits?

| Memory | Squeezed model that runs well | What to expect |
|---|---|---|
| 4 GB, or free Colab without a graphics card | up to 1.7B | simple questions, sorting texts |
| 8 GB | 3B to 4B | summaries, simple code, chats |
| 16 GB | 8B, with patience 14B | a useful helper for daily work |
| 32 GB | 14B to 30B | good quality |
| 64 GB and more | 70B, or large mixture-of-experts models | close to hosted services |

The file should have at most two thirds of the memory. A graphics card isn't necessary, but much faster.

## Results

**How far can you squeeze?** The loss of SmolLM2-135M-Instruct on a short story (original: 3.26):

| Bits | 8 | 6 | 5 | 4 | 3 | 2 |
|---|---|---|---|---|---|---|
| one ruler per table | 3.27 | 3.89 | 7.64 | 17.52 | 15.16 | 14.32 |
| **a ruler per 32 weights** | 3.27 | 3.29 | 3.30 | **3.67** | 5.23 | 16.09 |

**The same in a real program:** 100 school problems (GSM8K), with Ollama:

| Model | Level | File | Right answers |
|---|---|---|---|
| Qwen3-0.6B | Q2_K | 0.35 GB | 2% |
| Qwen3-0.6B | Q3_K_M | 0.41 GB | 30% |
| Qwen3-0.6B | Q4_K_M | 0.48 GB | 48% |
| Qwen3-0.6B | Q6_K | 0.62 GB | 56% |
| Qwen3-0.6B | Q8_0 | 0.80 GB | 54% |
| **Qwen3-0.6B** | **16 bits** | **1.5 GB** | **56%** |
| **Qwen3-1.7B** | **Q4_K_M** | **1.4 GB** | **76%** |
| Qwen3-4B | Q4_K_M | 2.5 GB | 79% |
| Qwen3-8B | Q4_K_M | 5.2 GB | 89% |

The two bold rows need the same memory. Differences of a few points are chance.

**Speed** on a laptop on battery (Ryzen 9, RTX 4060 with 8 GB), in tokens per second:

| Model (Q4_K_M) | Graphics card | Processor |
|---|---|---|
| Qwen3-0.6B | 234 | 35 |
| Qwen3-1.7B | 101 | 14 |
| Qwen3-4B | 55 | 6 |
| Qwen3-8B | 25 | not measured |

Speed times file size gives nearly the same number each time: about 130 GB per second on the graphics card, and about 18 on the processor. So the memory sets the pace.

**The quiet trap:** a chat with 1,690 tokens, and a window of only 1,024. Asked for the secret word from its beginning, the model said "Peace" instead of "pineapple". There was no warning.

## Ollama in five commands

| Command | What it does |
|---|---|
| `ollama pull qwen3:0.6b` | download a model |
| `ollama run qwen3:0.6b` | chat in the terminal (`/bye` ends it) |
| `ollama ls` | the models on this disk |
| `ollama ps` | what's in the memory, and is it on the graphics card? |
| `ollama rm qwen3:0.6b` | delete a model |

From Python (`pip install ollama`):

```python
import ollama
reply = ollama.chat("qwen3:0.6b", messages=[{"role": "user", "content": "What is the capital of France?"}], options={"temperature": 0})
print(reply.message.content)
```

Install it from [ollama.com/download](https://ollama.com/download). In Colab, a switch in the lesson installs it.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Does it fit? | choose your computer, and see which models run on it (works without a kernel) |
| **The ruler loses its marks** | ▶ real weights, from 8 bits down to 2 (works without a kernel) |
| The cliff | rotate bits, block size and loss in 3D (works without a kernel) |
| **The race** | ▶ the same answer on different hardware, in real time (works without a kernel) |
| **The squeezing machine** | squeeze a real model, and ask it something |
| The memory calculator | weights, notes, and what's left |
| **A chat window** | your own local chat, with settings |
| **Train one live** | ▶ can a model get used to few bits? |
| Quiz | seven questions |

## Exercises

1. What fits?
2. Squeeze a block.
3. How long may the text be?
4. What to forget.
5. Two weights in one byte.
6. Challenge: spend your bits wisely.

In the challenge, 4 bits everywhere give a loss of 3.67. With 6 bits for the token table, the last layer and the value tables, it's 3.42, for half a bit more on average.

<details>
<summary><b>Deep dive: K-quants, practising with few bits, and what else can be squeezed</b></summary>

**K-quants.** Our ruler always gives the largest weight of a block the last mark. That's simple, but not the best: sometimes it's better to cut off the giant a little, and get finer marks for all others. K-quants try several steps and keep the one with the smallest error. They also put 8 or 16 blocks together, and squeeze the steps themselves. And they give the sensitive tables more bits.

**Practising with few bits (QAT).** Rounding has no useful slope: a tiny change of a weight changes nothing, or it jumps. So the training uses a trick, the **straight-through estimator**: it calculates with the rounded weights, but passes the corrections on as if there had been no rounding. In our playground, a small model that practised with 2 bits has a loss of 4.04 with 2 bits. One that never practised: 4.44.

**Other rulers.** Some methods look at real texts while they squeeze (GPTQ, AWQ, importance matrices). They're more careful with those weights that matter for the texts. For training on small graphics cards, there's a 4-bit ruler with uneven marks (NF4). You'll meet it in M18.

**The notes can be squeezed, too.** With 8 bits instead of 16, the KV cache needs half the memory.

</details>

## Summary

- Memory for the weights: billions × bits / 8. Keep a third of your memory free.
- transformers: runs everywhere, good for looking inside. Ollama: keeps a squeezed model ready for all your programs.
- The model has no memory. Your program sends the whole conversation each time.
- Quantization works because each small block has its own ruler. Down to about 4 bits, little is lost. Below that comes a cliff.
- With the same memory, a larger model with 4 bits beats a smaller one with 16.
- The memory's speed limits the writing speed.
- Long chats lose their beginning without a word. Set `num_ctx`, and check how many tokens were really read.

## Further reading

- [Ollama documentation](https://docs.ollama.com/): installing, settings, all functions.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): the engine behind many local tools, with explanations of the formats.
- Tim Dettmers and others (2022), [LLM.int8()](https://arxiv.org/abs/2208.07339): why a few giant values matter so much.
- Elias Frantar and others (2022), [GPTQ](https://arxiv.org/abs/2210.17323), and Ji Lin and others (2023), [AWQ](https://arxiv.org/abs/2306.00978): careful squeezing.
- Tim Dettmers and Luke Zettlemoyer (2022), [The case for 4-bit precision](https://arxiv.org/abs/2212.09720): with the same memory, 4 bits are nearly always the best choice.
- Hugging Face, [Quantization](https://huggingface.co/docs/transformers/quantization/overview): the methods in the library.

## Navigation

← Previous: [M15-04 Temperature, top-k and top-p](../04-temperature-top-k-top-p/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-06 Using hosted LLM APIs](../06-using-hosted-llm-apis/) →
