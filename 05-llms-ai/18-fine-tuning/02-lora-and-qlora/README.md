# Full fine-tuning vs LoRA and QLoRA

*M18 Fine-tuning & Alignment · Part 5: LLMs & AI · Lesson 2 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/02-lora-and-qlora/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/02-lora-and-qlora/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/02-lora-and-qlora/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/02-lora-and-qlora/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • count the memory that a training needs<br>• build LoRA yourself: a small adapter next to frozen weights<br>• compare it with full fine-tuning<br>• take adapters off, swap them and merge them<br>• round the frozen weights to 4 bits (QLoRA)<br>• estimate which model fits on which graphics card |
| **Before you start** | [M02-08 SVD and PCA](../../../01-math/02-linear-algebra/08-svd-and-pca/), [M11-06 Training loop and optimizers](../../../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/), [M15-05 Running LLMs locally](../../15-nlp-llm/05-running-llms-locally/), [M18-01 When to prompt, use RAG, or fine-tune](../01-prompt-vs-rag-vs-fine-tune/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop. The cells of the lesson need about eight minutes on a processor, plus 270 MB of downloads the first time. No graphics card needed |
| **Model and data** | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache 2.0) and messages from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), sorted into six teams of our own. The bike shop is invented. The recorded runs with larger models used Qwen3 (Apache 2.0) |

## The picture

![A bar chart of right answers, of 96, when only the first layers of a training's change are kept. Rank 0: 0, rank 1: 10, rank 2: 51, rank 4: 69, rank 8: 76, rank 16: 81, rank 32: 82. The whole change: 82.](images/rank-of-the-change.png)

*Full fine-tuning moved 35 million weights, but a few simple layers of this change are enough. That's why LoRA works.*

## Why it matters

A language model is a very large set of numbers, called **weights**. Training it in the plain way (all weights change) needs far more memory than using it. For a model with 8 billion weights, that's about 130 GB. A graphics card for games has 8 to 24 GB. With the two tricks of this lesson, LoRA and QLoRA, such a model can be trained on one of these cards.

## Intuition

You have a large printed map, and a few roads have changed. You could print a new map. Or you lay a **transparent sheet** on top and draw only the changes.

- The map stays as it is.
- The sheet weighs nearly nothing.
- You can take it off again.
- You can have several sheets for the same map.

The map is the model. The sheet is the adapter of LoRA.

## Definitions

| Term | Meaning |
|---|---|
| full fine-tuning | training a finished model further with your own examples, where the weights themselves change |
| frozen weights | weights that stay as they are during the training |
| rank | the number of independent simple patterns in a table of numbers. A table of low rank can be written with two thin tables |
| LoRA | *low-rank adaptation*: the weights are frozen, and two thin tables next to them learn the change |
| adapter | these thin tables. They're stored in a small file of their own |
| alpha | a number that sets how strong the adapter is. The change is multiplied by alpha divided by the rank |
| merging | adding the change of the adapter to the weights, so that the adapter is no longer needed as a separate part |
| quantization | storing each weight with fewer bits, as the nearest of a few allowed values (marks) |
| NF4 | a set of 16 marks that stand close together near zero, where most weights are |
| QLoRA | LoRA on top of frozen weights that are stored with 4 bits |

## Three formulas

**1. Memory for full training.** For each trained weight, the computer keeps four numbers of 4 bytes each: the weight, its **gradient** (the direction in which it should move), and two notes of the **optimizer** Adam (the program that moves the weights). That's 16 bytes per weight:

$$\text{gigabytes} \approx 16 \times \text{billions of trained weights}$$

The vectors that the model calculates for your texts come on top.

**2. LoRA.** The large table $W$ stays frozen. The input $x$ also goes through two thin tables:

$$\text{output} = W x + \frac{\alpha}{r} B A x$$

$A$ squeezes $x$ down to $r$ numbers ($r$ is the rank). $B$ makes it long again. $\alpha$ is alpha.

**3. How many numbers learn.** For one table:

$$\text{trained numbers} = r \times (\text{rows} + \text{columns})$$

For a table of 1536 × 576 and rank 8, that's 16,896 numbers instead of 884,736.

## What fits on which card?

Calculated memory for the training, with rank 8 in all layers. The vectors of the texts are **not** included, so leave several gigabytes free for them.

| Model | Trained numbers with LoRA | Full | LoRA | QLoRA |
|---|---|---|---|---|
| Qwen3-0.6B | 5 million | 9.5 GB | 1.3 GB | 0.6 GB |
| Qwen3-1.7B | 9 million | 27.5 GB | 3.6 GB | 1.6 GB |
| Qwen3-4B | 17 million | 64.4 GB | 8.3 GB | 3.1 GB |
| Qwen3-8B | 22 million | 131.1 GB | 16.7 GB | 6.7 GB |
| Qwen3-14B | 32 million | 236.3 GB | 30.0 GB | 11.1 GB |
| Qwen3-32B | 67 million | 524.2 GB | 66.6 GB | 21.7 GB |

- **Full:** all weights are trained, 16 bytes each.
- **LoRA:** frozen weights with 16 bits, plus 16 bytes for each number of the adapter.
- **QLoRA:** the large tables with 4 bits, the other weights with 16 bits, plus the adapter.

## What we measured

**Three trainings.** SmolLM2-135M-Instruct learns to sort messages to a bank into six teams. Only the upper 10 of its 30 blocks (layers) take part. 96 solved messages, 48 training steps, tested with 96 other messages. We also ask for 24 capitals, to see what the model forgets. Before the training, it knew 22 of them.

| Way | Trained numbers | File | Messages right (of 96) | Capitals after (of 24) |
|---|---|---|---|---|
| full | 35,400,960 | 142 MB | 82 | 0 |
| LoRA, rank 8 | 814,080 | 3.3 MB | 81 | 0 |
| LoRA, rank 1 | 101,760 | 0.4 MB | 79 | 0 |

LoRA was nearly as good with far fewer numbers. It did **not** stop the forgetting. But with the adapter taken off, the model knew its 22 capitals again.

**The change is simple.** Every table of the full training had moved by less than 1%. We kept only the first layers of this change, found with the SVD (a method that splits a table into simple layers, the most important first):

| Layers kept (rank) | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| Messages right (of 96) | 0 | 10 | 51 | 69 | 76 | 81 | 82 |

**Rounded frozen weights** (in all blocks):

| Frozen weights | Capitals without an adapter (of 24) | Messages right with a new adapter (of 96) |
|---|---|---|
| 4 bits (NF4) | 23 | 82 to 83 |
| 3 bits | 0 | 73 to 77 |

**Rank and learning rate.** The **learning rate** sets the size of each training step. Here, each number is the share of 288 test messages that were right, as an average of three runs with different training messages.

| Rank | rate 0.0001 | rate 0.0005 | rate 0.002 | rate 0.01 |
|---|---|---|---|---|
| 1 | 0% | 40% | 82% | 84% |
| 2 | not run | not run | 87% | not run |
| 4 | not run | not run | 86% | not run |
| 8 | 0% | 76% | 89% | 71% |
| 16 | not run | not run | 88% | not run |
| 32 | not run | not run | 84% | not run |
| 64 | 70% | 86% | 86% | 0% |

Full training of the 10 blocks (learning rate 0.0002): **87%**.

**Larger models on a real card.** Measured on a laptop with an 8 GB card (RTX 4060): four texts of 256 tokens (pieces of words) per step, rank 8 in all blocks. To save memory, **gradient checkpointing** was on (see the deep dive). The models that fit were then trained with the 96 bank messages.

| Model | Way | Calculated without texts (GB) | Measured peak (GB) | Seconds per step | Messages right (of 96) | Capitals before | Capitals after |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | full | 9.5 | doesn't fit |  |  |  |  |
| Qwen3-0.6B | LoRA | 1.3 | 3.5 | 1.04 | 79 | 22 | 0 |
| Qwen3-0.6B | QLoRA | 0.6 | 2.9 | 1.19 | 78 | 18 | 0 |
| Qwen3-1.7B | full | 27.5 | doesn't fit |  |  |  |  |
| Qwen3-1.7B | LoRA | 3.6 | 5.8 | 0.80 | 85 | 24 | 0 |
| Qwen3-1.7B | QLoRA | 1.6 | 3.8 | 1.36 | 87 | 24 | 0 |
| Qwen3-4B | LoRA | 8.3 | doesn't fit |  |  |  |  |
| Qwen3-4B | QLoRA | 3.1 | 5.4 | 1.91 | 88 | 24 | 1 |

<details>
<summary><b>Optional deep dive</b></summary>

**Why does B start at zero, but not A?** With $B = 0$, the product $BA$ is zero, so the model starts exactly as before. $A$ holds small random numbers. Through them, $B$ gets a useful gradient at the first step, and after that $A$ gets one too. If both were zero, both gradients would be zero, and nothing would ever move.

**Why does the change have a low rank?** A likely reason: the new job is narrow. The model already reads the messages well. It only has to learn a few new things, such as which kind of message belongs to which team. A few patterns are enough to describe that. This is what we see in our experiment. It's not a guarantee: a very different or very broad job can need a higher rank.

**Why not train the 4-bit weights directly?** The marks are far apart, and the steps of a training are tiny. A weight that moves a little is rounded back to the same mark. After our **whole** full training, only 2.7% of the weights would land on another mark. A single step is much smaller still. The adapter keeps full precision, so its small steps aren't lost.

**Gradient checkpointing.** For the way back, the training must remember what each block has calculated for the texts. With checkpointing, it remembers only a part and calculates the rest again when needed. This saves memory and costs time.

**Relatives of LoRA.**
- **rsLoRA** scales the change by alpha divided by the square root of the rank, which helps at high ranks.
- **DoRA** trains the length of each weight vector separately and uses LoRA for its direction.

</details>

## Summary

- Full training needs about 16 bytes per weight, plus room for the texts.
- In our experiment, the training changed the weights only a little, and a change of low rank was enough.
- **LoRA** freezes the model and trains two thin tables. It needs $r \times (\text{rows} + \text{columns})$ numbers per table.
- An adapter is a small file. You can take it off, swap it or merge it.
- LoRA doesn't prevent forgetting while the adapter is on. Test the old skills too.
- **QLoRA** also rounds the frozen weights to 4 bits. The adapter keeps full precision.
- Try a few learning rates. A wrong one can ruin the training, whatever the rank.

## Further reading

- Edward Hu and others (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): the idea of the adapter.
- Tim Dettmers and others (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314): 4-bit weights and NF4.
- Dan Biderman and others (2024), [LoRA Learns Less and Forgets Less than Full Fine-Tuning](https://arxiv.org/abs/2405.09673): where the two ways differ on larger jobs.
- Hugging Face, [PEFT documentation](https://huggingface.co/docs/peft): the library that you use in practice.

## Navigation

← Previous: [M18-01 When to prompt, use RAG, or fine-tune](../01-prompt-vs-rag-vs-fine-tune/) · ↑ [M18 Fine-tuning & Alignment](../) · Next: [M18-03 Fine-tuning a small model on Colab](../03-fine-tune-small-model/) →
