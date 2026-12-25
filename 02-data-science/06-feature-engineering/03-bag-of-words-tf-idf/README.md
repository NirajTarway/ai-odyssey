# Text features: bag of words and TF-IDF

*M06 Feature Engineering · Part 2: Data Science · Lesson 3 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • split text into **tokens**, and check what the default rules throw away<br>• turn documents into **count vectors** (a **bag of words**), stored as a **sparse matrix**<br>• weight words with **TF-IDF**, and compute it by hand<br>• add **n-grams** (pairs of words, pieces of words) and keep the vocabulary in check with `min_df`<br>• compare text features fairly inside a **pipeline**, with measures that suit the task |
| **Before you start** | [M06-01 Encoding categorical variables](../01-encoding-categorical-variables/) and [M04-06 Types, duplicates, strings and dates](../../04-data-wrangling/06-types-duplicates-strings-dates/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [SMS Spam Collection](https://doi.org/10.24432/C5CC84) (UCI): 5,574 text messages labelled spam or ham (CC BY 4.0), downloaded once and cached, with simulated messages offline |

## The picture

![Scatter plot of six spam filters by false alarms and spam caught. TF-IDF on pieces of 2 to 5 characters is best on both: 3 false alarms and 596 caught.](images/spam-filters.png)

*Same messages, same model, six ways to turn text into numbers. The best way isn't based on whole words.*

## Why it matters

Much of the world's data is text, and models need numbers. The bag of words and TF-IDF are the classic way to make them: fast, easy to inspect, and still a strong baseline for spam filters, search and document sorting. Knowing their limits is also the best way to understand why the language models of Part 5 work differently.

## Intuition

Make one column per word of the vocabulary, and describe each document by how often it uses each word. The order of the words is lost ("dog bites man" = "man bites dog"), but for many tasks the words alone say most of it. Since each document uses only a few of the thousands of words, almost every number is 0, so only the non-zero ones are stored. TF-IDF then gives rare words more weight than words that are everywhere.

To compare features, the lesson borrows a **logistic regression** (a weight per column, added up to decide spam or not); [M08](../../../03-machine-learning/08-supervised/) covers it properly.

## Results from the lesson

| Topic | Finding |
|---|---|
| the data | 403 exact duplicates removed: 5,171 messages, 653 of them spam (12.6%). Letting everything through would be "87% accurate", so the lesson counts spam caught and false alarms |
| tokens | the default rule keeps tokens of 2+ characters, so "u", "r", "2" and "I" vanish |
| sparse matrix | 5,171 messages × 8,713 words, 0.15% filled: 360 MB as a full table, 0.84 MB sparse |
| TF-IDF | "to" and "you" get idf 2.2, "claim" 5.0, "prize" 5.3; 4,911 words appear in a single message (idf 8.86) |
| n-grams | words and pairs: 50,502 columns, 12,369 with `min_df=2`; pieces of 2-5 characters: 78,076 |
| stop words | scikit-learn's English list includes "call", "now" and "your", three of the most spam-like words |
| spam filters | caught (of 653) / false alarms (of 4,518): counts 571 / 11, TF-IDF 575 / 13, stop words removed 560 / 15, keeping 1-character tokens 588 / 9, words and pairs 587 / 12, pieces of characters 596 / 3 |
| limits | "fr33 pr1ze!! cl4im n0w" fools every filter; a placeholder in 226 normal messages became one of the strongest "ham" signals |

## The playground

| Section | What you do |
|---|---|
| Messages as a table | eight messages as counts, yes/no, TF-IDF, or with pairs of words (works without a kernel) |
| What a word is worth | every word's frequency, idf and spam share, with the stop words marked (works without a kernel) |
| How big is the vocabulary? | vocabulary size against `min_df` for words, pairs and character pieces (works without a kernel) |
| Your message as a vector | type a message and see its TF-IDF vector, the unknown tokens and the filter's verdict |
| Tune the spam filter | change tokens, weighting, stop words, `min_df` and `C`, and watch spam caught and false alarms |

## Exercises

1. Find the tokens the default rule throws away.
2. Count words over all messages without building the full table.
3. Compute TF-IDF by hand and match scikit-learn.
4. Find the two-word phrases that appear in the most spam.
5. Challenge: build a spam filter that catches 90% of the spam with at most 0.25% false alarms.

<details>
<summary><b>Deep dive: why TF-IDF needs a bolder model</b></summary>

TF-IDF scales every message's vector to length 1, so its values are small (a typical value is 0.1 to 0.5), while raw counts are 1, 2, 3. A logistic regression with **regularisation** (it keeps the weights small unless the data insists; scikit-learn's `C` sets how much) needs bigger weights to turn small TF-IDF values into a confident "spam". With the default `C = 1`, TF-IDF catches clearly less spam than counts; with `C = 10` (used in the lesson) they're close. In the playground, try `C = 0.1`: with TF-IDF the filter calls almost nothing spam. The lesson to take away: features and model settings interact, so compare feature choices with sensible settings for each, or tune both together ([M07](../../../03-machine-learning/07-ml-foundations/)).

</details>

## Summary

- Text → **tokens** → counts per document: a **bag of words**, one column per token, stored as a **sparse matrix**.
- **TF-IDF** weights counts by rarity (idf depends only on how many documents contain the word) and scales each row to length 1.
- **n-grams** recover some order and spelling; `min_df` removes the long tail of one-off tokens.
- Defaults (token rule, stop words) are choices: check them against your text.
- Put the vectorizer inside a **pipeline**, remove duplicates, and measure what matters (spam caught and false alarms, not accuracy).

## Data and citation

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259-262. Data set: Almeida, T., & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84) [Dataset]. UCI Machine Learning Repository, CC BY 4.0. The notebooks remove exact duplicate messages and don't change the messages otherwise.

## Further reading

- scikit-learn user guide, [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction): every option of the vectorizers.
- Dan Jurafsky and James H. Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/) (free draft), the chapters on words, n-grams and vector semantics.
- Christopher D. Manning, Prabhakar Raghavan and Hinrich Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/) (free online), chapter 6 on TF-IDF weighting.

## Navigation

← Previous: [M06-02 Creating new features](../02-creating-new-features/) · ↑ [M06 Feature Engineering](../) · Next: [M06-04 Feature scaling revisited and data leakage](../04-scaling-and-data-leakage/) →
