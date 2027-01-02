# When to prompt, use RAG, or fine-tune

*M18 Fine-tuning & Alignment · Part 5: LLMs & AI · Lesson 1 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell missing knowledge from wrong behaviour<br>• fine-tune a small language model on your laptop<br>• see why facts don't belong in the weights, and what a model forgets<br>• calculate when an own model pays off<br>• choose between a prompt, RAG, fine-tuning and a simple classifier |
| **Before you start** | [M12-05 Transfer learning](../../../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/), [M16-01 Prompt engineering basics](../../16-prompt-rag/01-prompt-engineering-basics/), [M16-03 Embeddings and semantic search](../../16-prompt-rag/03-embeddings-semantic-search/), [M16-05 Building a RAG pipeline](../../16-prompt-rag/05-rag-pipeline/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson need about four minutes on a processor, plus 360 MB of downloads the first time |
| **Model and data** | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (both Apache 2.0), an invented bike shop, and messages from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0) |

## The picture

![A bar chart of right answers about an invented bike shop, of 24, for simple questions and for new questions in other words. No help: 1 and 0. All facts in the prompt: 14 and 8. Only the right fact: 23 and 21. RAG: 22 and 15. Fine-tuned: 23 and 7.](images/facts-five-ways.png)

*The fine-tuned model knows the questions of its training by heart. Asked in new words, it gets most of them wrong. RAG looks them up.*

## Why it matters

A language model doesn't know your prices, and it doesn't use your form. You can repair that in three ways. They differ a lot in cost and effort, and each one repairs something else. If you choose the wrong one, you work for weeks and the problem is still there.

## Intuition

A clever new employee starts in your shop.

- **Prompt:** you give them a note. "Answer shortly. Be friendly."
- **RAG:** you give them a folder, and they look things up. If a price changes, you change one page.
- **Fine-tuning:** you send them to a training course. Afterwards they do the work without a note.

A course is good for a **skill**. Nobody would send an employee to a course to learn the price list by heart. Next Monday, the prices are different.

> **Rule of thumb:** fine-tuning teaches **how**, and documents tell **what**.

## Definitions

| Term | Meaning |
|---|---|
| prompt | the text that the model reads for one request |
| RAG | a search finds the right documents, and they're put into the prompt |
| fine-tuning | training a finished model further with your own examples; this changes its weights |
| frozen weights | weights that stay as they are during the training |
| catastrophic forgetting | a model loses old skills while it learns something new |
| break-even point | the number of requests from which an own model is cheaper |

The cost of a month:

$$\text{cost per month} = \text{fixed cost} + \text{requests} \times \text{cost per request}$$

A prompt has no fixed cost, but every request is expensive, because the model reads the whole prompt each time. An own model has a fixed cost (the computer, the examples, the tests), and short requests.

## The decision guide

| Step | Question | Tool |
|---|---|---|
| 1 | Have you tested a clear prompt with about 50 questions? | if not: **prompt** first |
| 2 | Is it a fixed list of labels, and you have 50 or more solved examples? | **embeddings + classifier** |
| 3 | Are facts missing? | a few pages: into the **prompt**; more, or changing often: **RAG** |
| 4 | Is the form or style wrong, although the prompt shows examples? | **fine-tuning**, if you have hundreds of good examples and many requests |
| 5 | Facts and form? | **RAG + fine-tuning** |
| 6 | Does it read well but think wrongly? | steps, a larger model, or Python |

The numbers are rules of thumb. Your own test decides.

## What we measured

**Facts.** 24 invented facts about a bike shop, asked with simple questions and in the new words of a customer. The model is tiny (135 million weights).

| Way | Simple questions (of 24) | New words (of 24) |
|---|---|---|
| no help | 1 | 0 |
| all facts in the prompt | 14 | 8 |
| RAG | 22 | 15 |
| only the right fact in the prompt | 23 | 21 |
| fine-tuned with the simple questions | 23 | 7 |

After the training, the model knew only 11 instead of 23 of 24 capitals. And when six facts changed, it still gave the six old answers. RAG gave the six new ones.

**A skill.** Sorting messages to a bank into six teams. With a prompt, the tiny model gets 0 of 96 right. After a training with 96 messages, it's 82. But a logistic regression on embeddings gets 87. With different numbers of examples, tested on 288 messages (average of three runs):

| Solved examples | 6 | 12 | 24 | 48 | 96 | 384 |
|---|---|---|---|---|---|---|
| embeddings + logistic regression | 69% | 78% | 87% | 91% | 92% | 95% |
| fine-tuned SmolLM2-135M | 47% | 59% | 75% | 85% | 87% | 93% |
| TF-IDF + logistic regression | 42% | 54% | 67% | 76% | 84% | 92% |

Larger models need no training for this, only a good prompt (the same 288 messages):

| Model | Clear task | + rules | + rules and 18 examples |
|---|---|---|---|
| Qwen2.5 0.5B | 22% | 38% | 76% |
| Qwen3 1.7B | 51% | 76% | 92% |
| Qwen3 4B | 78% | 86% | 94% |
| Qwen3 8B | 76% | 93% | 94% |

<details>
<summary><b>Optional deep dive: why are facts so hard to train?</b></summary>

**A pattern is shared, a fact stands alone.** Training moves the weights so that the right answers get more likely. With messages about lost cards, all examples push in the same direction. So a new message with other words profits, too. The closing time of a shop has nothing to do with the price of a helmet. Each fact needs its own push, and it's tied to the words of its question.

**What do larger studies say?**
- Ovadia and others (2023) compared both ways on several knowledge tests. RAG was clearly better than fine-tuning, also for facts that the model already knew in part.
- Gekhman and others (2024) trained a large model with facts that were new to it. It learned them slowly. And the more of them it learned, the more it invented elsewhere.

**Why does a model forget?** All skills use the same weights. The loss of the new task says nothing about the old ones, so nothing protects them. What helps: a small learning rate, few steps, some old tasks mixed into the training data, or changing far fewer numbers. That last idea is LoRA, in the next lesson.

**What about training with the documents themselves?** You can let a model read millions of pages of your field (continued pretraining). It learns the language of the field, and some facts. It needs far more text and computing time than most teams have, and the facts still get old.

</details>

## Summary

- Prompt and RAG change the **input**. Fine-tuning changes the **weights**.
- Knowledge is missing? Put it into the prompt, or use RAG. The behaviour is wrong? Prompt with examples first, then fine-tuning.
- A fine-tuned model learns your sentences, not your facts. Test it with new words.
- Also test what it could do **before**. Training can destroy old skills.
- For a fixed list of labels, try embeddings with a logistic regression first.
- Order: test, prompt, then RAG or a classifier, and fine-tuning last.

## Further reading

- Oded Ovadia and others (2023), [Fine-Tuning or Retrieval?](https://arxiv.org/abs/2312.05934): both ways compared on knowledge tests.
- Zorik Gekhman and others (2024), [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904): what happens when you train new facts.
- Chunting Zhou and others (2023), [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206): 1,000 very good examples are enough to teach a style.
- Hugging Face, [LLM Course](https://huggingface.co/learn/llm-course/): a free course, with chapters about fine-tuning.

## Navigation

← Previous: [M16-07 Evaluating LLM applications](../../16-prompt-rag/07-evaluating-llm-applications/) · ↑ [M18 Fine-tuning & Alignment](../) · Next: [M18-02 Full fine-tuning vs LoRA and QLoRA](../02-lora-and-qlora/) →
