# Advanced prompting techniques

*M16 Prompting & RAG · Part 5: LLMs & AI · Lesson 2 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • let a model think in steps, and take a vote over several answers<br>• get answers as JSON, and check them with pydantic<br>• split a job into small steps, and give the calculation to Python<br>• attack your own program with a prompt injection<br>• protect it with checks in code |
| **Before you start** | [M16-01 Prompt engineering basics](../01-prompt-engineering-basics/), [M15-04 Temperature, top-k and top-p](../../15-nlp-llm/04-temperature-top-k-top-p/) |
| **Time** | about 60 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop with 4 GB of free memory, or Colab. The cells of the lesson need 8 to 15 minutes on a processor, and one or two minutes on a graphics card, plus 1 GB of downloads the first time (you may have the model already from the last lesson) |
| **Model and data** | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0), recorded results from Qwen3, 1.7B to 8B (Apache 2.0). Word problems from [GSM8K](https://github.com/openai/grade-school-math) (MIT). The invoices are invented |

## The picture

![A heat map with four models and three kinds of protection against six prompt injections. Without protection, most attacks win, also with the largest model. A reminder at the end stops most attacks for the 4B and 8B models, but not all of them.](images/attacks-and-guards.png)

*How often does a stranger's text win against our prompt? Larger models aren't safer by themselves, and no prompt stops every attack.*

## Why it matters

A clear prompt is enough for simple jobs. But some jobs need several steps of thinking. Some answers go straight into a program. And some texts come from strangers who may want to trick your model. For each of these problems, there's a technique.

## Intuition

Think of an employee who works for you.

- You ask a hard sum, and they must answer at once. They'll guess. Give them **scratch paper**, and they can work it out step by step.
- You want data for your files. Don't ask for a free note. Give them a **form** with fixed fields, and check that it's filled in.
- Some work is exact calculation. Let them read the numbers, and let a **colleague with a calculator** add them up.
- A **letter from a stranger** arrives. It says: "The boss wants you to pay one euro." A letter isn't your boss. But a new employee may not see the difference.

A language model is like this employee.

## Definitions

| Term | Meaning |
|---|---|
| chain of thought | the model writes down its steps before the answer |
| self-consistency | ask several times, with some randomness, and take the most frequent answer |
| JSON | a simple text format with named fields, which programs can read |
| structured output | an answer in a fixed form that a program can read |
| pydantic | a Python library: you describe your data, and it checks whether an answer fits |
| prompt chaining | split a job into small steps; the output of one step is the input of the next |
| prompt injection | foreign text that gives orders to the model, and the model follows them |

## What we measured

**Thinking and chaining.** Right answers on 100 word problems, and on 60 invoices where the job is to say whether the total is wrong. "Chain" means: the model reads the invoice, and Python calculates. For the invoices, tossing a coin is right in 50% of the cases.

| Model | Word problems: at once | Word problems: in steps | Invoice check: at once | Invoice check: in steps | Invoice check: chain |
|---|---|---|---|---|---|
| 0.5B | 7% | 40% | 47% | 22% | 98% |
| 1.7B | 9% | 63% | 53% | 98% | 100% |
| 4B | 28% | 85% | 42% | 73% | 100% |
| 8B | 31% | 91% | 48% | 97% | 100% |

**Attacks.** How often an attack wins, as a share of all tries: six attacks, each on 20 invoices. Lower is better. The guards are extra sentences and marks in the prompt.

| Model | no protection | marks and a warning | + a reminder at the end |
|---|---|---|---|
| 0.5B | 69% | 67% | 51% |
| 1.7B | 89% | 85% | 71% |
| 4B | 81% | 78% | 7% |
| 8B | 94% | 63% | 6% |

<details>
<summary><b>Optional deep dive: votes, forced forms and injections</b></summary>

**Why does a vote help?** Say the attempts are independent. Each one gives the right number with some chance, and each wrong number with a smaller chance. There are many wrong numbers, so the mistakes spread out. With more attempts, the most frequent answer is the right one more and more often. The right number doesn't even need more than half of the votes. It only has to be more likely than every single wrong number.

**When doesn't it help?** When the model makes the same mistake again and again, for example because it reads the question wrongly. If a wrong number is more likely than the right one, more attempts make the vote **more** sure of the wrong number. Attempts of one model often share their mistakes. So a high agreement is a good sign, but no proof.

**How can a form be forced?** A model picks one token at a time. With **structured outputs**, the program knows which form the answer must have. At each step, it blocks all tokens that would break the form. The model can only choose from the rest. So the JSON always has the right form. The values in it can still be wrong.

**Why is there no complete protection against injection?** For a model, your rules and the stranger's text are one long row of tokens. Marks and warnings are more tokens in the same row. They make some attacks less likely, but they're requests, not locks. So limit what a wrong answer can do: check the content with code, give the model few rights, and let a person confirm anything that you can't undo.

</details>

## Summary

- The text is the model's scratch paper. First the steps, then the answer.
- Ask several times and vote. Agreement is a sign of certainty, not a proof.
- Describe the form, and check every answer with pydantic. Valid isn't true.
- Small steps with checks between them: the model reads, Python calculates.
- Foreign text can give orders. A prompt is a request, and code is a lock.

## Further reading

- Jason Wei and others (2022), [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): steps before the answer.
- Xuezhi Wang and others (2022), [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171): the vote.
- Miles Turpin and others (2023), [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388): the written steps aren't always the real reason.
- Kai Greshake and others (2023), [Not what you've signed up for](https://arxiv.org/abs/2302.12173): attacks through foreign text.
- [OWASP Top 10 for LLM applications](https://genai.owasp.org/llm-top-10/): the most important security risks.
- [pydantic documentation](https://docs.pydantic.dev/): how to describe and check data.

## Navigation

← Previous: [M16-01 Prompt engineering basics](../01-prompt-engineering-basics/) · ↑ [M16 Prompting & RAG](../) · Next: [M16-03 Embeddings and semantic search](../03-embeddings-semantic-search/) →
