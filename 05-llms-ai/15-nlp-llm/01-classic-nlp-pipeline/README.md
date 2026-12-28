# Classic NLP pipeline

*M15 NLP & LLM Basics · Part 5: LLMs & AI · Lesson 1 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • clean real text and cut it into tokens<br>• decide whether to remove stop words<br>• tell stemming from lemmatization<br>• build a critic that tells praise from complaint<br>• read which words convinced it<br>• measure which steps really help |
| **Before you start** | [M06-03 Bag of words and TF-IDF](../../../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/) and [M08-03 Logistic regression](../../../03-machine-learning/08-supervised/03-logistic-regression/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All cells of the lesson take one to two minutes |
| **Data** | film reviews from IMDB ([Maas and others, 2011](https://huggingface.co/datasets/stanfordnlp/imdb)), loaded when you run the notebook |

## The picture

![A short review, each word in a coloured box. Boring and bad are dark red, wonderful and excellent are dark green, all other words are pale. The verdict above it says: chance of positive 36%.](images/how-the-critic-reads.png)

*The critic sees single words, without their order. So it stumbles over "isn't bad", and doubts a review that any person would call praise.*

## Why it matters

Not every job with text needs a large language model. To sort letters, spot complaints or judge reviews, a small model that counts words is often enough. It learns in seconds, runs on any computer, and shows you its reasons. And if you do use something larger, this is the ruler that it has to beat.

## Intuition

Imagine you sort letters without reading them properly. You only skim for single words. "Refund", "broken", "terrible": the pile for complaints. "Thanks", "wonderful": the other pile. You'll be right most of the time. You'll be wrong when somebody writes "not bad at all".

The pipeline does exactly that. It turns each text into a bag of words, and a small model learns from examples how much each word counts.

## Definitions

| Term | Meaning |
|---|---|
| NLP | natural language processing: computers that work with human language |
| token | one piece of a text, here a word or a number |
| stop word | a very common word such as "the". The usual lists also contain "not" |
| stemming | cutting off endings by rules: "boring" → "bore", "movies" → "movi" |
| lemmatization | looking up the basic form in a dictionary: "feet" → "foot" |
| n-gram | a run of n neighbours, for example the pair "not good" |
| sentiment analysis | deciding whether a text is positive or negative |
| domain shift | the same task, but another kind of text than in the training |

## The pipeline

```mermaid
flowchart LR
    A["raw text"] --> B["clean:<br>web code, capitals"] --> C["tokens"] --> D["optional:<br>stop words, stems, pairs"] --> E["TF-IDF"] --> F["logistic<br>regression"] --> G["chance of<br>positive"]
```

## The formula

$$\text{chance of positive} = \sigma \Big( b + \sum_{\text{words}} w_{\text{word}} \cdot \text{tf-idf}_{\text{word}} \Big)$$

- **tf-idf** is large if a word is frequent in this text and rare in the others.
- $w$ is the learned weight of the word: above 0 for praise, below 0 for complaint.
- $b$ is a start value, and $\sigma$ (the sigmoid) squeezes the sum into the range from 0 to 1.

**By hand,** for "A great story, but the ending is boring.":

| Word | tf-idf | Weight | Push |
|---|---|---|---|
| great | 0.36 | +8.59 | +3.12 |
| story | 0.34 | +0.57 | +0.19 |
| ending | 0.55 | −1.17 | −0.64 |
| boring | 0.58 | −9.22 | −5.36 |
| the other four, and the start value | | | +0.11 |
| **sum** | | | **−2.58** |

The sigmoid of −2.58 is 0.07. So the critic says: 7% positive.

## Results

All models learned from 10,000 reviews and were compared on 5,000 others.

| Critic | Right |
|---|---|
| a list with 20 good and bad words, nothing learned | 71% |
| single words | 88.5% |
| stop words removed | 88.5% |
| stems | 88.3% |
| pairs of words added | **89.1%** |

**The cleaning steps hardly matter.** Each of these numbers is uncertain by about 0.9 points. More data matters: from 1,000 to 10,000 reviews, the critic with single words goes from 82% to 88.5%.

**The exam:** on 5,000 reviews of films that never appear in the training set, the critic with pairs gets 89.1% right. Where it's more than 90% sure, it's nearly always right.

**The average hides what breaks.** The chance of "positive" for five short sentences:

| Sentence | Single words | Stop words removed | Pairs |
|---|---|---|---|
| The film is good. | 99% | 98% | 89% |
| The film is **not good**. | 88% ✘ | 98% ✘ | 29% |
| There is **nothing good** about it. | 5% | 98% ✘ | 7% |
| The film is bad. | 1% | 0% | 2% |
| The film is **not bad**. | 0% ✘ | 0% ✘ | 3% ✘ |

**What it has learned:** "worst" is by far the strongest word. Among the strongest praise are "7" and "8", because many reviewers write "7/10" into their text. That's a shortcut which won't help with other texts.

## When to use it, and when not

| Your situation | Take |
|---|---|
| sort texts by topic or opinion, with some hundred labelled examples or more | **this pipeline first** |
| every decision needs a reason | this pipeline |
| very few labelled examples | a pretrained model |
| irony, or "not only ... but also" | a transformer |
| answer questions, summarise, translate | a large language model |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **A review on the conveyor belt** | ▶ from raw text to the verdict (works without a kernel) |
| **How a critic learns** | ▶ guess, compare, blame, update, test (works without a kernel) |
| Words in space | rotate 3,000 words in 3D (works without a kernel) |
| The families of a stem | click into them (works without a kernel) |
| Word lab | three stemmers and a dictionary |
| Your review | type, and see which words push the verdict |
| Fool the critic | turn a bad review with three words |
| **Train a critic live** | ▶ watch single words get their weight |
| Quiz | seven questions |

## Exercises

1. Clean a messy text.
2. N-grams.
3. A small stemmer.
4. Repair "not bad".
5. Why did it say that?
6. Challenge: the same job, other texts.

In exercise 4, "The film is not bad" goes from 0% to 80% positive. In the challenge, the critic of long reviews gets only 71% of short sentences by professional critics right. The solution reaches 81%.

<details>
<summary><b>Deep dive: why do stop words and stems matter so little?</b></summary>

**The model weighs for itself.** Logistic regression can give "the" a weight near 0. So there's no need to remove it by hand. Stop-word lists come from a time when every column cost memory, and from search engines, where all words count the same.

**A stem ties weights together.** If "bored" and "boring" share a column, the model learns one weight from more examples. That helps if each word is rare, so with few texts. With many texts, each form has enough examples of its own, and small differences become useful: "wonderful" isn't "wonder".

**Regularization does a similar job.** The penalty on large weights ([M08-02](../../../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/)) keeps rare words close to 0 until there's enough evidence.

**Where it's different:** in languages with many forms per word, such as Finnish or Turkish, a verb can have hundreds of them. There, stems or lemmas help much more. Pieces of words, the topic of the next lesson, solve the same problem without rules for each language.

</details>

## Summary

- The pipeline: clean, tokenize, perhaps simplify, turn into numbers, fit a small model.
- Every step throws something away. Ask whether you need it.
- Stop-word lists contain "not" and "nothing". For opinions, that's a trap.
- Stemming cuts by rules, lemmatization looks up the basic form.
- TF-IDF with logistic regression gets about 89% of the film reviews right. More data helps far more than more cleaning.
- Test with a few sentences of your own: the average hides what breaks.

## Further reading

- Dan Jurafsky and James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/): the standard textbook, free online. The early chapters cover tokens and text classification.
- Steven Bird, Ewan Klein and Edward Loper, [Natural Language Processing with Python](https://www.nltk.org/book/): the free book on NLTK.
- scikit-learn, [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction): all options of the vectorizers.
- Martin Porter, [The Porter stemming algorithm](https://tartarus.org/martin/PorterStemmer/): the rules, by their author.
- Andrew Maas and others (2011), [Learning word vectors for sentiment analysis](https://aclanthology.org/P11-1015/): the paper behind the data.

## Navigation

← Previous: [Part 4 capstone](../../../04-deep-learning/capstone/) · ↑ [M15 NLP & LLM Basics](../) · Next: [M15-02 Subword tokenizers](../02-subword-tokenizers-bpe-wordpiece/) →
