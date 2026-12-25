# Entropy, cross-entropy and KL divergence (optional)

*M01 Statistics & Probability · Part 1: Math · Lesson 19 of 29 (optional)*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/19-entropy-cross-entropy-kl/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/19-entropy-cross-entropy-kl/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/19-entropy-cross-entropy-kl/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/19-entropy-cross-entropy-kl/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • measure **surprise** in bits, −log₂ p<br>• compute **entropy** (average surprise) for coins, dice and English letters<br>• compute **cross-entropy** and use it as a **loss** to score probability forecasts<br>• measure the gap between distributions with the **KL divergence**, and know why it isn't symmetric<br>• choose the best question with **information gain**, the idea behind decision trees |
| **Before you start** | [Lesson 9: Probability basics](../09-probability-basics-sets-counting/), [Lesson 11: Random variables](../11-random-variables-expectation-variance/) (expected value) and [Lesson 18: Markov chains](../18-markov-chains/) |
| **Time** | about 135 minutes (lesson 50, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. Shakespeare (1.1 MB), Seattle weather (50 KB) and the penguins data download in seconds, each with an offline fallback |

## The picture

![Two bars for a fair coin next to a curve of entropy against the chance of heads: the curve peaks at 1 bit at 0.5 and falls to 0 at both ends.](images/entropy-of-a-coin.png)

*How uncertain is a coin? Most when it's fair (1 bit), not at all when it always lands the same way.*

## Why it matters

Every classifier and every language model you will train later is trained by minimising **cross-entropy**: the average surprise of the right answers under the model's probabilities. Entropy says how unpredictable data is, which is the limit of compression; KL divergence measures how far a model is from the truth and appears in variational autoencoders and in fine-tuning language models; information gain is how decision trees choose their questions. This optional lesson gives you the intuition before those lessons need it.

## Intuition

```
  surprise of an event          −log₂ p        coin 1 bit, die six 2.6 bits, 'z' in Shakespeare 10.6 bits
  entropy  H(p)                 average surprise under the truth          letters: 4.19 bits (26 equal: 4.70)
  cross-entropy  H(p, q)        average surprise when you expect q        ≥ H(p), infinite if q says "impossible"
  KL divergence  KL(p ‖ q)      H(p, q) − H(p): the extra bits            0 only when q = p; not symmetric
```

**Scoring forecasts** (Seattle, 2015, bits per day, lower is better): always 50% → 1.00; the usual chance of rain → 0.97; a weather chain using today → 0.87; the same chain made overconfident (5% / 95%) → 1.33; certain and sometimes wrong → ∞.

## Definitions

| Term | Definition |
|---|---|
| **surprise** (self-information) | −log₂ p(x) bits for an outcome of probability p(x) |
| **entropy** H(p) | −Σ p(x) log₂ p(x): the average surprise; at most log₂ k for k outcomes |
| **bit / nat** | units with log base 2 / base e; 1 nat = 1.443 bits |
| **cross-entropy** H(p, q) | −Σ p(x) log₂ q(x): the average surprise when the truth is p and you expect q |
| **KL divergence** KL(p ‖ q) | Σ p(x) log₂ (p(x)/q(x)) = H(p, q) − H(p) ≥ 0 |
| **conditional entropy** H(Y \| X) | the average entropy of Y once X is known |
| **mutual information** | H(Y) − H(Y \| X): the bits that knowing X saves about Y |
| **information gain** | the mutual information between a question's answer and the label: entropy before minus the weighted entropy after |
| **log loss** | cross-entropy between outcomes and predicted probabilities: the standard classification loss |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| entropy of a fair coin / a fair die / a 90:10 coin | 1 / 2.585 / 0.469 bits |
| entropy of Shakespeare's letters | 4.19 bits (26 equal letters: 4.70); next symbol given the previous one: 3.32 bits |
| predicting the second half's letters from the first half | cross-entropy 4.193 vs entropy 4.192 (KL 0.001 bits); a model built from 200 letters: ∞ |
| KL(first letters ‖ all letters) vs the reverse | 0.33 vs 0.42 bits; KL(all letters ‖ last letters) = ∞ (j and q never end a word) |
| the best first question about a penguin's species | flipper length ≤ 206 mm: 0.81 of 1.51 bits |

<details>
<summary><strong>Optional deep dive: why these formulas</strong></summary>

### Why the logarithm?

Shannon asked for a measure of information that is larger for rarer events and **adds up for independent events**. Since probabilities of independent events multiply, the only such measure is a logarithm: I(x) = −log p(x). The base only sets the unit.

### Gibbs' inequality

KL(p ‖ q) ≥ 0, with equality only when q = p. It follows from log x ≤ x − 1: Σ p log(q/p) ≤ Σ p (q/p − 1) = Σ q − Σ p ≤ 0. So cross-entropy is minimised exactly at the truth, which is why minimising it teaches a model the true probabilities (a *proper scoring rule*).

### Cross-entropy and maximum likelihood

For data x₁, ..., xₙ and a model q, the average log loss −(1/n) Σ log q(xᵢ) is the cross-entropy between the data's empirical distribution and q. Minimising it is the same as maximising the likelihood Π q(xᵢ) ([Lesson 21](../21-estimation-mle/)).

### Source coding

Shannon's source coding theorem: no lossless code for symbols from p can average fewer than H(p) bits per symbol, and codes within 1 bit of it exist (Huffman, 1952). Coding with a model q costs H(p, q) bits: the KL divergence is the price of the wrong model.

</details>

## Summary

- **Surprise** = −log₂ p; **entropy** is the average surprise, the unpredictability of a variable and the limit of compression.
- **Context lowers entropy**: Shakespeare's letters carry 4.19 bits alone, 3.32 given the previous symbol.
- **Cross-entropy** H(p, q) ≥ H(p): wrong expectations always cost extra bits, and a model that calls something impossible pays infinity.
- **KL divergence** is the extra cost, H(p, q) − H(p): zero only for the right model, and not symmetric.
- **Cross-entropy is the loss** for classifiers and language models: it rewards honest probabilities and punishes confident mistakes. **Information gain** picks a decision tree's questions.

## Further reading

- C. E. Shannon (1948), "A Mathematical Theory of Communication", *Bell System Technical Journal* 27. The paper that started it, still readable.
- D. J. C. MacKay (2003), *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, chapters 1-6. Free online from the author's website.
- C. Olah (2015), "Visual Information Theory", colah.github.io. A picture-based introduction to entropy, cross-entropy and KL.
- T. M. Cover and J. A. Thomas (2006), *Elements of Information Theory*, 2nd edition, Wiley. The standard reference.
- Data: [tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) (public-domain plays), [Seattle weather](https://github.com/vega/vega-datasets) (NOAA, via vega-datasets) and [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (CC0).

## Navigation

← Previous: [M01-18 Markov chains](../18-markov-chains/) · Next: [M01-20 Sampling and sampling distributions](../20-sampling-sampling-distributions/) →
