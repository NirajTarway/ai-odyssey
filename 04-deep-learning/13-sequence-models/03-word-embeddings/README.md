# Word embeddings

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 3 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/03-word-embeddings/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/03-word-embeddings/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/03-word-embeddings/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/03-word-embeddings/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain how a word gets its place in space<br>• train your own word vectors with skip-gram<br>• find similar words with the cosine similarity<br>• calculate with words, and test how often it works<br>• measure prejudice in word vectors<br>• use pretrained vectors when you have few examples |
| **Before you start** | [M13-02 LSTM and GRU](../02-lstm-gru/) and [M02-02 The dot product](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. Training the vectors takes about half a minute |
| **Data** | [GloVe](https://nlp.stanford.edu/projects/glove/) word vectors, [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (600 Wikipedia articles), and the [film reviews](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) of the last lesson |

## The picture

![Three maps of 45 words after 1, 3 and 8 training rounds. At first numbers, months, countries and music are mixed up. After 8 rounds each group has its own place.](images/families-find-each-other.png)

*Nobody drew these groups. The network only learned which words stand near each other in 600 Wikipedia articles.*

## Why it matters

For a computer, "cat" and "dog" are as different as "cat" and "seven". Word embeddings turn each word into a point in space, and similar words lie close together. Nobody enters the meaning by hand: it comes from reading. Search engines, translators and every large language model begin with this step.

## Intuition

"He poured a glass of cold **zorble**." You've never seen the word, but you know that you can drink it. The words around it tell you.

A network can play this game millions of times: do these two words really stand near each other in a text, or are they a random pair? To win, it must give similar places to words with similar company. The game is thrown away. The places are what we keep.

## Definitions

| Term | Meaning |
|---|---|
| word embedding | a list of numbers (a vector) for each word, learned from texts |
| one-hot vector | zeros with a single 1; all words are equally far apart |
| cosine similarity | 1 = same direction, 0 = nothing in common |
| skip-gram | learning vectors by telling real neighbours from random words |
| negative sample | a random word as a wrong neighbour |
| window | how many words to the left and right count as neighbours |
| word2vec | the program (Google, 2013) that made skip-gram famous |
| GloVe | vectors from counts of common neighbours (Stanford, 2014) |
| pretrained | learned before, with other and usually much more data |

## The formula

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

**By hand,** with vectors of two numbers. All of them are compared with $a = (3, 4)$, which has the length 5:

| $b$ | $a \cdot b$ | Length of $b$ | Cosine |
|---|---|---|---|
| (6, 8) | 18 + 32 = 50 | 10 | 50 / 50 = 1: same direction, only longer |
| (4, 3) | 12 + 12 = 24 | 5 | 24 / 25 = 0.96: very similar |
| (−4, 3) | −12 + 12 = 0 | 5 | 0: nothing in common |

Skip-gram lowers this loss for each pair of a word $w$ and its real neighbour $c$, with $k$ random words $r$:

$$-\log \sigma(w \cdot c) - \sum_{r} \log \sigma(-w \cdot r)$$

The first part pulls real neighbours together, the second pushes random words away.

## Results

**Calculating with words:** Paris − France + Japan = ? (132 riddles with 12 countries)

| Rule | Right |
|---|---|
| the three given words can't be the answer (the usual trick) | 94% |
| all words are allowed | 83% |

Capitals are the best case. "Man is to king as woman is to ..." gives **king**, if you allow it.

**Good film or bad film?** (1,066 new sentences)

| Labelled sentences | Average of word vectors | Counting words |
|---|---|---|
| 100 | 63% | 55% |
| 1,000 | 71% | 68% |
| 8,530 | 72% | 78% |

![Line chart: with 50 to 1,000 labelled sentences, the average of word vectors is ahead of counting words. At about 2,500 sentences the lines cross, and with all 8,530 counting words wins with 78% against 72%.](images/a-flying-start.png)

With few examples, knowledge from elsewhere wins. With many, the average throws too much away. The best of both, a network that starts with the vectors and reads the order of the words, reaches about 80%: that's in the exercises.

## Which vectors do I take?

```mermaid
flowchart TD
    A["Words or texts → numbers"] --> B{"Do you compare whole sentences?"}
    B -- yes --> C["A sentence embedding model (M16)"]
    B -- no --> D{"Many labelled examples?"}
    D -- yes --> E["Start simple: count words (TF-IDF)"]
    D -- no --> F{"Usual language, or a special field?"}
    F -- usual --> G["Pretrained vectors: GloVe, fastText"]
    F -- "special, with lots of text" --> H["Train your own: skip-gram"]
```

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| The space of words | rotate the words in 3D, hover for the neighbours (works without a kernel) |
| Watch the vectors learn | round by round, from chaos to families (works without a kernel) |
| Calculate with words | ten riddles, with the hidden trick made visible (works without a kernel) |
| Your own axes | sort words by size, mood, age or gender (works without a kernel) |
| Who are your neighbours? | type any words |
| The word calculator | b − a + c = ? |
| **Word vectors, live** | press ▶ and watch families appear out of nothing |
| Quiz | seven questions |

## Exercises

1. How similar are two words?
2. The odd one out.
3. The pairs for skip-gram.
4. Remove a direction, and see why that doesn't remove the prejudice.
5. A network that knows words from the start.
6. Challenge: better than counting words.

<details>
<summary><b>Deep dive: what skip-gram really calculates</b></summary>

Let $x = w \cdot c$ be the score of a word $w$ and a neighbour $c$. In a text with $D$ pairs, let the pair occur $n(w, c)$ times, and the words $n(w)$ and $n(c)$ times. With $k$ random words per pair, the wrong pair $(w, c)$ is drawn about $k \, n(w) \, n(c) / D$ times. All terms of the loss with this $x$:

$$\ell(x) = -n(w, c) \log \sigma(x) - k \, \frac{n(w) \, n(c)}{D} \log \sigma(-x).$$

Set the derivative to zero. With $\sigma'(x) = \sigma(x)\,\sigma(-x)$:

$$n(w, c) \, \sigma(-x) = k \, \frac{n(w) \, n(c)}{D} \, \sigma(x) \quad\Rightarrow\quad e^x = \frac{n(w, c) \, D}{k \, n(w) \, n(c)},$$

$$x = \log \frac{P(w, c)}{P(w) \, P(c)} - \log k.$$

The fraction compares how often the two words really meet with how often they would meet by chance. Its logarithm is called *pointwise mutual information*. So the best dot products form a table of these values, and skip-gram looks for short vectors that rebuild this table as well as possible: a relative of the [SVD](../../../01-math/02-linear-algebra/08-svd-and-pca/). Omer Levy and Yoav Goldberg showed this in 2014.

(Here, wrong words are drawn by their frequency. In practice, as in our notebook, the frequency is raised to the power 0.75, so that rare words are drawn a little more often.)

</details>

## Summary

- Words with similar company get similar vectors.
- Skip-gram plays "real neighbour or random word?" and keeps the vectors.
- Compare vectors with the cosine similarity.
- Some directions have a meaning, but count before you believe an analogy.
- The vectors repeat the prejudices of their texts.
- With few labelled examples, pretrained vectors are a flying start.
- One vector per word can't handle words with two meanings. Attention can.

## Further reading

- Jay Alammar (2019), [The illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/): many pictures.
- Tomáš Mikolov and others (2013), [Distributed representations of words and phrases](https://arxiv.org/abs/1310.4546): skip-gram with negative samples.
- Jeffrey Pennington, Richard Socher and Christopher Manning (2014), [GloVe](https://nlp.stanford.edu/projects/glove/).
- Tolga Bolukbasi and others (2016), [Man is to computer programmer as woman is to homemaker?](https://arxiv.org/abs/1607.06520), and the answer by Hila Gonen and Yoav Goldberg (2019), [Lipstick on a pig](https://arxiv.org/abs/1903.03862).
- Dan Jurafsky and James Martin, [Speech and language processing](https://web.stanford.edu/~jurafsky/slp3/): the chapter on embeddings, free online.

## Navigation

← Previous: [M13-02 LSTM and GRU](../02-lstm-gru/) · ↑ [M13 Sequences and Transformers](../) · Next: [M13-04 Attention](../04-attention/) →
