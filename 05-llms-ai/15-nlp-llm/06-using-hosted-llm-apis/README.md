# Using hosted LLM APIs

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 6 of 7 · optional*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/solutions.ipynb) |

**This lesson is optional, and it's free.** A small **practice host** inside the notebooks plays the part of the paid services. You need no key, and you pay nothing.

## At a glance

| | |
|---|---|
| **You will learn to** | • store an API key safely<br>• send requests with Anthropic's and OpenAI's packages<br>• give rules, hold a conversation, and stream an answer<br>• calculate the cost before the bill arrives<br>• handle rate limits and errors<br>• decide what you may send |
| **Before you start** | [M15-03 How large language models work](../03-how-llms-work/), [M15-04 Temperature, top-k and top-p](../04-temperature-top-k-top-p/), [M15-05 Running LLMs locally](../05-running-llms-locally/) |
| **Time** | about 50 minutes for the lesson, 1½ hours for the exercises |
| **Compute** | any laptop, or Colab. The cells of the lesson need about one minute, plus 270 MB of downloads the first time |
| **Keys** | none needed. With a key of your own, you change one word and talk to the real models (that costs money) |
| **Model** | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache 2.0), behind the practice host |

## The picture

![A chart with the turns of a chat to the right and its price in dollars upwards. If everything is sent again each time, the line bends upwards and reaches 8.56 dollars after 100 turns. With prompt caching, it stays nearly straight and reaches 1.19 dollars.](images/the-price-of-a-long-chat.png)

*The service has no memory, so each turn sends the whole chat again. Caching makes that cheap.*

## Why it matters

The largest language models don't fit into your laptop. But you can rent them, one question at a time: your program sends a text over the internet, and gets an answer back. Most AI products work like this. You need to know three things: how to ask, how to keep your key safe, and what it costs.

## Intuition

An **API** is a counter where programs can order something. You don't see the kitchen. You only need to know how to fill in the order form.

A local server is such a counter on your own computer. A hosted API is the same thing on somebody else's computers. So three things are new: a **key** (who's asking, and who pays), a **price** (per token, for what you send and for what you get), and **limits** (many customers share the computers).

The counter has **no memory**. Each order must bring the whole conversation again. That's why long chats become expensive.

## Definitions

| Term | Meaning |
|---|---|
| API | application programming interface: a counter where programs order something |
| API key | a long secret text that says who pays. It works like a password |
| environment variable | a small note that the operating system hands to your programs |
| token | the unit that a model reads and writes, and that you pay for |
| system prompt | your rules as the developer. They stand above the conversation |
| streaming | each piece of the answer arrives as soon as it's written |
| stop reason | why the answer ended, for example because it was cut off by the limit |
| prompt caching | the provider keeps what it has read, and reads it again for a small part of the price |
| rate limit | how many requests and tokens you may send per minute |
| exponential backoff | after each failure, wait twice as long |

## How a request travels

```mermaid
flowchart LR
    P["your program<br>keeps the whole<br>conversation"] -->|"key + model + limit + messages"| S["the provider<br>(or the practice host)"]
    S -->|"checks: key, rate limit, model"| M["model"]
    M -->|"token by token"| S
    S -->|"text + stop reason + usage"| P
```

## The formulas

**The cost of one request:**

$$\text{cost} = \frac{\text{tokens in} \times \text{input price} + \text{tokens out} \times \text{output price}}{1{,}000{,}000}$$

By hand: 2,000 tokens in and 500 out, at 4 and 20 dollars per million. $2{,}000 \times 4 + 500 \times 20 = 18{,}000$, so the request costs 0.018 dollars, about two cents.

**A long chat** sends everything again each turn. With 100 tokens per question and 300 per answer, turn 1 sends 100 tokens, turn 2 sends 500, turn 3 sends 900. After 20 turns, you've sent 78,000 tokens, though you've typed only 2,000.

## Hosted or local?

| Take a hosted model, if | Take a local one, if |
|---|---|
| the task is hard: long texts, code, many steps | the task is simple: sorting, extracting |
| you need it now and then | it runs day and night |
| you have no graphics card | you have one |
| you're allowed to send the texts to a company | the texts must not leave the house |

## Results

**Prices** in dollars per million tokens, on 31 December 2026:

| Model | Input | Input from the cache | Output |
|---|---|---|---|
| Claude Opus 5.6 | 4 | 0.20 | 20 |
| Claude Sonnet 5.6 | 2 | 0.10 | 10 |
| Claude Haiku 5.5 | 0.10 | 0.01 | 0.50 |
| GPT-6.3 Astra | 8 | 0.40 | 40 |
| GPT-6.2 Sol | 2 | 0.10 | 10 |
| GPT-6 Luna | 0.10 | 0.01 | 0.50 |

Prices change often. Some models have a second price list for very long texts.

**One long chat** with Claude Opus 5.6 (100 tokens per question, 300 per answer):

| Turns | Everything sent again | With prompt caching |
|---|---|---|
| 20 | \$0.43 | \$0.17 |
| 100 | \$8.56 | \$1.19 |

**Rush hour:** 60 programs ask at the same moment. The host serves 10 at once, and then 10 more per second (a simulation).

| How they try again | Last one served after | Requests |
|---|---|---|
| doubling the wait | 31.5 s | 235 |
| **doubling + luck** | **5.0 s** | **181** |

Without luck, all the refused programs come back at the same moment. With a bit of randomness, they spread out.

## Which errors are worth a second try?

| Number | Meaning | What to do |
|---|---|---|
| 400 | something in the request is wrong | correct your code |
| 401 | the key is wrong or missing | check the key |
| 404 | this model (or address) doesn't exist | check the spelling |
| 429 | you're too fast, or your money is used up | wait, then try again. If the money is used up, waiting doesn't help |
| 500 and above | a problem at the provider | wait, then try again |

Both packages try twice more by default (`max_retries`).

## The same idea, two packages

| | Anthropic | OpenAI |
|---|---|---|
| request | `client.messages.create(...)` | `client.responses.create(...)` |
| rules | `system="..."` | `instructions="..."` |
| limit | `max_tokens` (you must set it) | `max_output_tokens` |
| the text | the blocks of the type `text` in `content` | `output_text` |
| cut off? | `stop_reason == "max_tokens"` | `status == "incomplete"` |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Take a request apart | click through a request and its answer (works without a kernel) |
| **Waiting or watching** | ▶ the same answer with and without streaming (works without a kernel) |
| What does one dollar buy? | choose a task, compare six models (works without a kernel) |
| The price of a long chat | rotate turns, length and dollars in 3D (works without a kernel) |
| The monthly bill | plan your own app |
| **A chat with a bill** | chat, and look at what really travels |
| **Rush hour, live** | ▶ many programs want an answer at once |
| Leak hunter | find the code that gives the key away |
| Quiz | seven questions |

## Exercises

1. The bill.
2. Hide the keys.
3. Translate a conversation.
4. A conversation that doesn't break.
5. Wait, but not forever.
6. Challenge: a helper with a purse, for both providers.

<details>
<summary><b>Deep dive: caching, thinking, and randomness in the waiting time</b></summary>

**Prompt caching.** At Anthropic, you add `cache_control={"type": "ephemeral"}` to the request. With Opus 5.6, storing costs 1.25 times the input price, and reading 0.05 times. The text stays for five minutes, and it must have at least 512 tokens. At OpenAI, caching works by itself. The part that stays the same must be at the beginning.

**Thinking.** Large models can think before they answer. The thoughts count as output, and they count towards the limit, too. If the limit is small, the text can be empty. The newest large models don't have a temperature any more. Instead, you choose how much they may think.

**Backoff.** If the answer says how long to wait (`retry-after`), do that. If not, wait 1, 2, 4, 8 seconds, with a bit of randomness. Without it, all customers who were sent away together come back together.

</details>

## Summary

- A hosted model is a server at somebody else's place. You pay per token, in both directions.
- **The key is a password.** It lives in an environment variable, never in the code. If it got out, delete it on the provider's website.
- Set a small spending limit before you start.
- Look at three things in each answer: the text, the reason for stopping, and the usage.
- The service has no memory. Long chats become expensive. Caching helps.
- After 429 and 500 upwards: wait, double the time, try again.
- Think before you send: is it yours to send? Can you leave out names?

## Further reading

- [Claude documentation](https://platform.claude.com/docs/en/home): how to use Anthropic's API.
- [OpenAI API documentation](https://developers.openai.com/api/docs): how to use OpenAI's API.
- Current prices: [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), [OpenAI](https://developers.openai.com/api/docs/pricing).
- What happens with your data: [Anthropic](https://privacy.claude.com/), [OpenAI](https://developers.openai.com/api/docs/guides/your-data).
- The Python packages: [anthropic](https://github.com/anthropics/anthropic-sdk-python), [openai](https://github.com/openai/openai-python).

## Navigation

← Previous: [M15-05 Running LLMs locally](../05-running-llms-locally/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-07 LLM limitations](../07-llm-limitations/) →
