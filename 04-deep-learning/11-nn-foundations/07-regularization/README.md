# Regularization: Dropout, Weight Decay, Batch Norm, Early Stopping

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 7 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/07-regularization/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/07-regularization/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/07-regularization/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/07-regularization/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see when a network learns by heart<br>• stop at the best round and keep its weights<br>• write dropout yourself, and use weight decay and batch norm<br>• choose the right cure, and know when you need none |
| **Before you start** | [M11-06 The training loop](../06-training-loop-optimizers/), [M08-02 Ridge and lasso](../../../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| **Time** | about 80 minutes for the lesson, 90 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT licence, 30 MB, downloaded once), with some labels made wrong on purpose |

## The picture

![Left: the training loss falls steadily, the validation loss falls and then rises after round 8. Right: the share of right answers falls from 81% to 67% while the network repeats more and more of the wrong labels, up to 90%.](images/learning-mistakes-by-heart.png)

*A network and 3,000 careless labels: first it finds the pattern, then it learns the mistakes by heart.*

## Why it matters

Real data has mistakes in it, and there's never enough of it. A network with 270,000 weights can learn 3,000 pictures by heart, including every wrong label. Then its training loss looks wonderful, and it fails on anything new.

## Intuition

Two students prepare for an exam. One learns last year's answers by heart, even the wrong ones. The other one understands the subject. As long as you ask last year's questions, the first one looks better.

Regularization makes learning by heart hard:

- **Early stopping:** close the book at the right moment.
- **Dropout:** random team members are missing at each training match, so everyone has to learn to play.
- **Weight decay:** everything you don't use regularly is slowly forgotten.
- **More data:** nobody learns a million answers by heart.

## Definitions

| Term | Meaning |
|---|---|
| regularization | everything that makes learning by heart harder |
| early stopping, patience | stop after a number of rounds (the patience) without a better validation loss, and go back to the best weights |
| dropout | in training, set each output to 0 with probability $p$, and divide the others by $1 - p$ |
| weight decay | in each step, $w \leftarrow w - \eta \cdot \text{slope} - \eta \lambda w$ |
| batch normalisation | $\hat z = (z - \text{mean}) / \sqrt{\text{variance} + \epsilon}$ over the batch, then a learned scale and shift |
| train mode, eval mode | dropout and batch norm behave differently in training and in use: `net.train()`, `net.eval()` |

## Results from the lesson

3,000 training pictures, 27% of them with a wrong label. Share of right answers on 10,000 validation pictures:

| Method | After 40 rounds | In the best round |
|---|---|---|
| nothing | 66% | 81% |
| weight decay | 75% | 81% |
| batch norm | 64% | 80% |
| dropout 0.5 | 80% | 81% |
| dropout 0.5 + weight decay | 80% | 82% |

(Your numbers can differ by a point or two.) With the right labels, the plain network reaches 84%. With all 50,000 pictures, 88 to 89%.

![Left: validation accuracy over 40 rounds for seven methods. The curves without dropout rise to 80% and then fall to 64 to 75%; the curves with dropout end between 77 and 80%. Right: bars for the last and the best round of each method; the best rounds are all close to 80%.](images/who-forgets-the-mistakes.png)

*Dropout holds its level, the others learn the mistakes. Early stopping rescues nearly everyone.*

## The playground

| Section | What you do |
|---|---|
| Switch the techniques on and off | compare eight combinations (works without a kernel) |
| Who plays today? | see twelve dropout teams and their answers (works without a kernel) |
| A bumpy or a smooth surface | rotate the answer of a network in 3D (works without a kernel) |
| Signals through ten layers | see what batch norm does to them (works without a kernel) |
| How patient are you? | choose the patience of early stopping |
| More data or more tricks? | mix pictures, wrong labels and dropout |
| **Overfitting, live** | press ▶, watch the gap open, and close it again |
| Quiz | seven questions |

## Exercises

1. Early stopping by hand.
2. Your own dropout.
3. A class that stops in time and restores the best weights.
4. How fast does weight decay work?
5. Your own batch normalisation, compared with PyTorch's.
6. Challenge: beat the careless labelling team.

## Which cure?

```mermaid
flowchart TD
    A{"Is the training<br>loss low?"} -->|no| B["No regularization!<br>Larger network, better training,<br>batch norm if it's deep"]
    A -->|yes| C{"Is the validation loss<br>much higher?"}
    C -->|no| D["Done. Test once."]
    C -->|yes| E["More or cleaner data<br>possible?"]
    E -->|yes| F["Do that first"]
    E -->|no| G["Early stopping (always),<br>then dropout or weight decay"]
```

<details>
<summary><b>Deep dive: dropout is a hidden weight penalty</b></summary>

Take a single linear neuron $\hat y = \sum_i w_i x_i$ with the squared loss, and use dropout on the inputs: $\tilde x_i = m_i x_i / (1 - p)$, where $m_i$ is 1 with probability $1 - p$, otherwise 0.

The average stays the same: $E[\tilde x_i] = x_i$. The variance is

$$\text{Var}(\tilde x_i) = x_i^2 \, \frac{p (1 - p)}{(1 - p)^2} = x_i^2 \, \frac{p}{1 - p}.$$

The expected value of a square is the square of the mean plus the variance. So the average loss over all masks is

$$E\left[(y - \textstyle\sum_i w_i \tilde x_i)^2\right] = \left(y - \textstyle\sum_i w_i x_i\right)^2 + \frac{p}{1 - p} \sum_i w_i^2 x_i^2.$$

That's the normal loss plus a **penalty for large weights**, as in ridge regression. The penalty is stronger for inputs with large values. With $p = 0.5$, the factor is 1, with $p = 0.8$ it's 4. In deep networks, the formula isn't exact any more, but the effect goes in the same direction.

</details>

## Summary

- Networks first learn the pattern, then the exceptions, and the mistakes, by heart.
- Early stopping is free. Always keep a **copy** of the best weights.
- Dropout switches off random neurons in training. Weight decay shrinks all weights in each step.
- Batch norm makes deep networks easier to train. It's hardly a protection against overfitting.
- Call `net.train()` for training and `net.eval()` for everything else.
- More and cleaner data beats all techniques.

## Further reading

- Nitish Srivastava and others (2014), [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html).
- Sergey Ioffe, Christian Szegedy (2015), [Batch normalization](https://arxiv.org/abs/1502.03167).
- Ilya Loshchilov, Frank Hutter (2017), [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101): AdamW.
- Chiyuan Zhang and others (2016), [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530): networks can learn completely random labels.
- Dive into Deep Learning, [Dropout](https://d2l.ai/chapter_multilayer-perceptrons/dropout.html).

## Navigation

← Previous: [M11-06 The training loop](../06-training-loop-optimizers/) · ↑ [M11 Neural Network Foundations](../) · Next: [M11-08 Debugging and monitoring training](../08-debugging-monitoring-training/) →
