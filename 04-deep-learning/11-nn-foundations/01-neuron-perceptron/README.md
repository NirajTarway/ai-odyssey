# The Neuron and the Perceptron

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 1 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/01-neuron-perceptron/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/01-neuron-perceptron/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/01-neuron-perceptron/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/01-neuron-perceptron/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compute what an artificial **neuron** does, and see it as a line<br>• train it with the **perceptron rule**: learn only from mistakes<br>• say when that must work, and when it never ends<br>• explain why one neuron fails at **XOR**, and why two layers don't |
| **Before you start** | [M02-02 Dot products](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/), [M08-03 Logistic regression](../../../03-machine-learning/08-supervised/03-logistic-regression/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (no GPU needed) |
| **Data** | Iris flowers and handwritten digits, both included in scikit-learn |

## The picture

![Left: the four points of XOR with two parallel lines, OR and NAND, that cut out a strip containing 01 and 10. Right: in the coordinates given by the two neurons, 01 and 10 fall on the same point, and a single line separates them from 00 and 11.](images/new-coordinates-for-xor.png)

*Two neurons give the points new coordinates. Then one line is enough. That's the idea behind deep networks.*

## Why it matters

The largest language models consist of the same small block: multiply, add up, apply a simple function. Whoever understands one neuron, its line and its limits, understands why networks have **layers**.

## Intuition

A neuron is a small committee chair. Each input has a voice. Some voices count more, some count against. The chair adds them up, and says "yes" if the sum passes a hurdle. Learning means: after each wrong decision, listen a bit more to those who were right, and a bit less to those who were wrong.

## Definitions

| Term | Formula | In words |
|---|---|---|
| score | $z = \mathbf{w}\cdot\mathbf{x} + b$ | weighted sum plus bias |
| step activation | output 1 if $z > 0$, else 0 | fire or stay silent |
| decision line | $\mathbf{w}\cdot\mathbf{x} + b = 0$ | perpendicular to $\mathbf{w}$, shifted by $b$ |
| perceptron rule | on a mistake: $\mathbf{w} \leftarrow \mathbf{w} + y\mathbf{x}$, $b \leftarrow b + y$, with $y = \pm 1$ | turn towards the example, or away from it |
| linearly separable | some line has all +1 on one side and all −1 on the other | the case in which the rule finishes |

## Results from the lesson

| Experiment | Result |
|---|---|
| setosa or versicolor, standardised | done after 8 corrections, 100% right |
| the same flowers in plain centimetres | 1,245 corrections |
| versicolor or virginica (they overlap) | never settles: 76% to 95%, up and down |
| rules with two yes/no inputs | 14 of 16 can be learned; not XOR, not "same" |
| rules with three yes/no inputs | 104 of 256 |
| two digits, 64 pixels | 94 to 99% of new images right |

![Four pictures of 100 flowers and a line. After the first correction 74 percent of the flowers are on the right side, after the second 95 percent, after the eighth all of them.](images/learning-from-mistakes.png)

*Each mistake turns the line. After eight corrections, all flowers are on the right side.*

## The playground

| Section | What you do |
|---|---|
| Learn from every mistake | step through the corrections (works without a kernel) |
| Lift XOR off the table | rotate the puzzle in 3D (works without a kernel) |
| All 16 rules | which ones can a neuron do? (works without a kernel) |
| Little room, long search | narrow the gap (works without a kernel) |
| You are the neuron | three sliders, 100 flowers |
| Two digits of your choice | train a reader, look at its template |
| **Train it live** | press ▶: every tick is one mistake and one correction, on your own two clouds |
| Quiz | seven questions |

## Exercises

1. Build two gates.
2. One correction by hand.
3. Write the learning rule.
4. What is within reach?
5. Calm the nervous neuron: averaged weights.
6. Challenge: ten neurons read ten digits.

## How it learns

```mermaid
flowchart LR
    A["next example"] --> B["z = w·x + b"] --> C{"right side?"}
    C -- yes --> A
    C -- no --> D["w ← w + y·x<br>b ← b + y"] --> A
    C -. "a whole round<br>without mistakes" .-> E["finished"]
```

<details>
<summary><b>Deep dive: why the rule must finish</b></summary>

Put the bias into the weights by adding a 1 to each example. Suppose a perfect arrow $\mathbf{u}$ of length 1 exists, with $y_i\,\mathbf{u}\cdot\mathbf{x}_i \ge \gamma$ for all examples, and all examples have a length of at most $R$. After $k$ corrections:

1. **The weights grow in the right direction.** Each correction adds at least $\gamma$ to $\mathbf{u}\cdot\mathbf{w}$. So $\mathbf{u}\cdot\mathbf{w} \ge k\gamma$.
2. **But they don't grow fast.** Each correction happens at a mistake, where $y\,\mathbf{w}\cdot\mathbf{x} \le 0$. So $\lVert\mathbf{w}\rVert^2$ grows by at most $R^2$, and $\lVert\mathbf{w}\rVert \le \sqrt{k}\,R$.

Together: $k\gamma \le \mathbf{u}\cdot\mathbf{w} \le \lVert\mathbf{w}\rVert \le \sqrt{k}\,R$, and therefore $k \le (R/\gamma)^2$. No random starting point, no learning rate, no assumption about the distribution of the data.

</details>

## Summary

- A neuron adds up evidence and decides along a line.
- The perceptron rule learns from mistakes only, and finishes if a line separates the classes.
- A small margin, unscaled data or sorted data make it slow. With overlap, it never stops.
- XOR needs a second layer, which gives the data new coordinates.

## Data and citation

- Iris: R. A. Fisher (1936), *The use of multiple measurements in taxonomic problems*. Included in scikit-learn.
- Digits: E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI, CC BY 4.0. Included in scikit-learn.

## Further reading

- Frank Rosenblatt (1958), [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519), *Psychological Review* 65.
- Marvin Minsky and Seymour Papert (1969), *Perceptrons*, MIT Press.
- Michael Nielsen, [Neural Networks and Deep Learning, chapter 1](http://neuralnetworksanddeeplearning.com/chap1.html): free online book.
- 3Blue1Brown, [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)

## Navigation

← Previous: [Part 3 capstone project](../../../03-machine-learning/capstone/) · ↑ [M11 Neural Network Foundations](../) · Next: [M11-02 A multilayer perceptron from scratch](../02-multilayer-perceptron-scratch/) →
