# Subword tokenizers: BPE and WordPiece

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 2 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why language models read pieces of words<br>• build byte-pair encoding (BPE) by hand, and check it against a library<br>• tell WordPiece from BPE<br>• read the output of real tokenizers<br>• count what a text costs, in any language<br>• avoid the trap of special tokens |
| **Before you start** | [M15-01 Classic NLP pipeline](../01-classic-nlp-pipeline/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All cells of the lesson take about one minute |
| **Data** | film reviews from IMDB ([Maas and others, 2011](https://huggingface.co/datasets/stanfordnlp/imdb)), the [Universal Declaration of Human Rights](https://www.unicode.org/udhr/) in 14 languages, and the tokenizers of GPT-2, BERT and Qwen3, all loaded when you run the notebook |

## The picture

![The sentence "an unforgettable story about gryphons" in five lines of coloured boxes. Without merges, it's 33 single letters. With 100 merges, 20 pieces; with 1,000, 12; with 5,000, 8; and with 19,935 merges, 7 pieces: an, unforgettable, story, about, gry, ph, ons.](images/one-sentence-five-vocabularies.png)

*The more merges, the longer the pieces. The word "gryphons" never occurred in the training. It stays in pieces, but it isn't lost.*

## Why it matters

A language model never sees your words. It sees **tokens**: pieces of text from a fixed list, each with a number. You pay per token. The memory of a chat is measured in tokens. And some strange mistakes come from them: a model that can't count the letters in "strawberry" has never seen its letters.

## Intuition

Imagine a box of rubber stamps. With one stamp per word, the box is huge, and still there's no stamp for the name of your cat. With one stamp per letter, you can print everything, but it takes ages.

So you take a mix. Common words such as "the" and "film" get their own stamp. For the rest, there are stamps with pieces: "un", "able", "ing", and in the end, single letters. You can print every word, and most of them quickly. BPE finds out **which** stamps are worth having: it looks at what you print most often.

## Definitions

| Term | Meaning |
|---|---|
| token | one piece of text that the model reads: a word, a piece of a word, a sign |
| vocabulary | the fixed list of all tokens, each with a number |
| subword | a piece of a word, such as "un" or "able" |
| BPE | byte-pair encoding: glue the most frequent pair of neighbours, again and again |
| merge | one such step. The tokenizer keeps the merges in their order |
| WordPiece | the sister of BPE in BERT: another choice of the pair, `##` inside a word, longest piece first |
| byte-level BPE | BPE that starts with the 256 possible bytes instead of letters |
| `[UNK]` | "unknown": the token for everything that can't be built |
| special token | a signal for the model, not a text: end, padding, a new message |

## How BPE learns, and how it cuts

```mermaid
flowchart LR
    A["words,<br>cut into letters"] --> B["count all pairs<br>of neighbours"] --> C["glue the most<br>frequent pair"] --> D{"enough<br>pieces?"}
    D -- no --> B
    D -- yes --> E["list of merges"] --> F["new text: repeat<br>the merges in order"] --> G["tokens<br>with numbers"]
```

**By hand,** with "low" (5 times), "lower" (2), "newest" (6) and "widest" (3):

| Step | Most frequent pair | How often | New piece |
|---|---|---|---|
| 1 | e + s | 6 + 3 = 9 | es |
| 2 | es + t | 9 | est |
| 3 | l + o | 5 + 2 = 7 | lo |
| 4 | lo + w | 7 | low |

Now the new word "lowest" becomes `low | est`, although it never occurred.

## The formula of WordPiece

$$\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$$

- $\text{count}(ab)$: how often $a$ and $b$ stand next to each other.
- $\text{count}(a)$ and $\text{count}(b)$: how often each of them occurs at all.

BPE takes the most frequent pair. WordPiece takes the pair with the highest score: two pieces that **belong together**. In the example above, "i" and "d" score 3 / (3 · 3) = 0.33, and "e" and "s" only 9 / (17 · 9) = 0.06.

Careful: the `WordPieceTrainer` of the library `tokenizers` counts pairs as BPE does. In our test, it chose the same pairs as BPE.

## Results

**Unknown words.** A list of 33,575 words from 10,000 reviews misses 1.8% of the words in new reviews. But 81% of the new reviews contain at least one unknown word. With pieces, nothing is unknown.

**Our BPE,** about 25 lines of Python, finds the same 1,000 merges in the same order as the library.

**The size of the vocabulary:**

| Pieces | 256 | 1,000 | 5,000 | 20,000 | 40,000 |
|---|---|---|---|---|---|
| tokens per word | 5.63 | 2.09 | 1.49 | 1.27 | 1.22 |

**The price of a language.** The same text, compared with English:

| | Spanish | German | Chinese | Russian | Greek | Hindi |
|---|---|---|---|---|---|---|
| GPT-2 (2019) | 2.0 × | 2.3 × | 2.9 × | 6.6 × | 7.2 × | **8.8 ×** |
| Qwen3 (2025) | 1.4 × | 1.6 × | 0.9 × | 1.7 × | 5.3 × | 5.1 × |

**Three real tokenizers:**

| Text | GPT-2 | BERT | Qwen3 |
|---|---|---|---|
| `unputdownable` | un, put, down, able | un, ##put, ##down, ##able | un, put, down, able |
| ` 1234567` | 123, 45, 67 | 123, ##45, ##6, ##7 | one token per digit, and one for the space |
| `café` | c, af, é | cafe (the accent is lost) | ca, fé |
| 🙂 | two parts of a character | `[UNK]` | one token |
| ` strawberry` | one token | one token | one token |

**No help for the critic.** The model of M15-01, which only counts, gets 88.5% of the reviews right with whole words, 86.4% with 5,000 pieces and 88.2% with 20,000. Pieces are made for models that read in order.

## When to use what

| Your situation | Take |
|---|---|
| you use a pretrained model | its own tokenizer, always |
| you count words for a simple classifier | whole words |
| you train a language model from zero | byte-level BPE, on texts like the ones it will see |
| many languages, or a lot of code | compare tokenizers on your own texts first |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **Watch BPE glue** | ▶ count, glue, count, glue (works without a kernel) |
| **A text melts together** | ▶ from 0 to 20,000 merges (works without a kernel) |
| Pieces in space | rotate 3,000 pieces in 3D (works without a kernel) |
| The family tree of a word | click into it (works without a kernel) |
| **Your text** | type, and see coloured tokens with their numbers from three tokenizers |
| The price of a language | 14 languages (works without a kernel), and a bill |
| The most expensive word | find a word that GPT-2 has to chop up |
| **Train a tokenizer live** | ▶ BPE or WordPiece, on reviews or in four languages |
| Quiz | seven questions |

## Exercises

1. Put the pieces together.
2. The bill.
3. Make it fit.
4. Text that arrives in crumbs.
5. Is greedy good enough?
6. Challenge: more text in fewer tokens.

In exercise 5, you'll see that BERT's simple rule "longest piece first" is longer than necessary for only 139 of 50,330 words. In the challenge, pieces that cross the borders of words bring 1.49 tokens per word down to 1.38.

<details>
<summary><b>Deep dive: Ġ, spaces, and why a tokenizer never crosses certain borders</b></summary>

**Why Ġ?** GPT-2 works with bytes, but its files should be readable. So each of the 256 bytes got a visible sign. Bytes that are already visible, such as "a" or "!", stand for themselves. The other 68, among them the space and the line break, got the signs from number 256 on. The space is byte 32, and it became Ġ. That's why "é" looks like "Ã©" in such lists: two bytes, two signs.

**The step before BPE.** Before BPE starts, the text is cut by a fixed pattern (the **pre-tokenizer**): words with the space in front, runs of digits, runs of punctuation. No merge can cross these borders. That's a decision by people, not by data. It keeps the training fast, because each different word is needed only once, with its count. And it forbids pieces such as "of the". The challenge lifts this rule.

**Numbers** show how much this step matters. GPT-2 lets BPE decide, and gets "123 | 45 | 67". Qwen3 cuts all digits apart by its pattern.

**A tokenizer can't be changed later.** Each number belongs to one row in the table of vectors that the model has learned. With another tokenizer, all rows would mean something else.

</details>

## Summary

- Word lists always miss something. Single letters make texts too long. Pieces of words are the way between.
- BPE glues the most frequent pair, again and again. New text is cut by repeating the merges.
- WordPiece prefers pairs that belong together, marks inner pieces with ##, and takes the longest piece first.
- Starting with bytes means that every text can be written.
- Tokens decide price, speed and memory. The same text can need nine times as many in another language.
- A model and its tokenizer belong together.

## Further reading

- Hugging Face, LLM course: [Byte-Pair Encoding](https://huggingface.co/learn/llm-course/chapter6/5) and [WordPiece](https://huggingface.co/learn/llm-course/chapter6/6), step by step.
- Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe): byte-level BPE in short, clean Python.
- Rico Sennrich, Barry Haddow and Alexandra Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/): the paper that brought BPE from file compression to language. Our small example comes from it.
- Aleksandar Petrov and others (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425).
- Alisa Liu and others (2025), [SuperBPE](https://arxiv.org/abs/2503.13423): pieces that cross the borders of words.
- Hugging Face, [Tokenizers](https://huggingface.co/docs/tokenizers/index): the documentation of the library.

## Navigation

← Previous: [M15-01 Classic NLP pipeline](../01-classic-nlp-pipeline/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-03 How LLMs work](../03-how-llms-work/) →
