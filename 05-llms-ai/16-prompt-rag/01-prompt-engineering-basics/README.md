# Prompt engineering basics

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 1 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write a clear task with context, examples and a fixed form<br>• use the system prompt<br>• build a test for a prompt, and read its mistakes<br>• improve a prompt step by step, one change at a time<br>• tell a real improvement from luck |
| **Before you start** | [M15-05 Running LLMs locally](../../15-nlp-llm/05-running-llms-locally/), [M15-07 LLM limitations](../../15-nlp-llm/07-llm-limitations/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop with 4 GB of free memory, or Colab. The cells of the lesson need two to five minutes, plus 1 GB of downloads the first time |
| **Model and data** | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0), recorded results from Qwen3, 1.7B to 8B (Apache 2.0). Messages from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0) |

## The picture

![A bar chart with five prompts for the same model. Right answers out of 48: 0 with the vague prompt, 11 with a clear task, 18 with context, 27 with 6 solved examples, and 33 with 18 solved examples. A dashed line at 8 shows pure guessing.](images/five-prompts-one-model.png)

*The same model with five prompts. Not one weight has changed.*

## Why it matters

The text that you send to a language model is called the **prompt**. The same model, with the same weights, can be useless with one prompt and useful with another. Changing a prompt costs nothing but a little thinking. So it's the first thing to try, long before you train anything.

## Intuition

Think of a new colleague on their first day. They're clever and friendly, but they know nothing about your company, and they never ask back. If you say "Sort this", they'll do **something**. If you give them the list of teams, a sentence about each one, and three solved cases, they can start.

A prompt is this note for the new colleague. What you don't write down, the model doesn't know.

## Definitions

| Term | Meaning |
|---|---|
| prompt | the text that a model gets before it answers |
| prompt engineering | improving this text step by step, with a test |
| context | everything the model needs to know about your case |
| zero-shot | a prompt without solved examples |
| few-shot | a prompt with a few solved examples |
| system prompt | the place for the rules of the one who builds the program |
| practice messages, exam | messages for improving the prompt, and other ones for the final test |

**The five parts of a good prompt:** task, context, examples, form of the answer, input. Not every prompt needs all of them.

## What we measured

Right answers when four models sort 288 messages of a bank into six teams (pure guessing: 17%):

| Prompt | 0.5B | 1.7B | 4B | 8B |
|---|---|---|---|---|
| vague: "Sort this message." | 0% | 0% | 0% | 0% |
| clear task, choices and form | 22% | 51% | 78% | 76% |
| + context: what each team does | 38% | 76% | 86% | 93% |
| + 6 solved examples | 58% | 88% | 94% | 96% |
| + 18 solved examples | 76% | 92% | 94% | 94% |
| context + "you are a world-class expert" | 28% | 82% | 91% | 92% |
| context + "I'll give you a tip of 200 dollars" | 35% | 58% | 89% | 92% |

<details>
<summary><b>Optional deep dive: examples, luck and the limits of prompts</b></summary>

**Why do examples work?** No weight changes. A model has learnt to continue patterns, and solved examples are a pattern. They show the form of the answer, the possible answers, and what kind of text to expect. Researchers have found that even examples with wrong solutions can help, because they still show these things ([Min and others, 2022](https://arxiv.org/abs/2202.12837)). We've tried it with 18 examples, all of them with a wrong solution. The right answers are then 17%, 61%, 73% and 82% for the four models. So here, the solutions matter a lot.

**How large is the luck?** If a prompt is right with the chance $p$, and you test it with $n$ messages, the 95% interval is about $p \pm 1.96\sqrt{p(1-p)/n}$. For $p = 0.8$ and $n = 48$, that's ±11 points. If both prompts see the same messages, compare them message by message: count only those where exactly one of them is right (the sign test, [M01-25](../../../01-math/01-statistics/25-non-parametric-tests/)).

**When isn't a prompt enough?** If the knowledge is too long for a prompt, a search must find the right part first (RAG, later in this module). If you'd need hundreds of examples, or the same style a million times, fine-tuning may be cheaper (M18). If the task needs exact steps, give the model tools (M19).

</details>

## Summary

- What you don't write, the model doesn't know.
- Build the test first. Then improve: a clear task, context, examples, a fixed form.
- Examples: real, balanced, mixed, and never from your test.
- Magic words are a lottery: the same words help one model and hurt the next one.
- A perfect form isn't a perfect answer. Check both.
- Read the mistakes, change one thing, measure again. Keep an exam for the end.

## Further reading

- [Prompt Engineering Guide](https://www.promptingguide.ai/): a free overview of many techniques.
- [Prompt engineering overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) by Anthropic: practical advice, also useful for other models.
- Tom Brown and others (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165): the paper that made few-shot prompting famous.
- Mingqian Zheng and others (2023), [When "A Helpful Assistant" Is Not Really Helpful](https://arxiv.org/abs/2311.10054): a large test of "You are an expert".

## Navigation

← Previous: [M15-07 LLM limitations](../../15-nlp-llm/07-llm-limitations/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-02 Advanced prompting techniques](../02-advanced-prompting-techniques/) →
