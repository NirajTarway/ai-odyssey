# The Training Loop, Optimizers and Learning-Rate Schedules

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 6 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/06-training-loop-optimizers/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/06-training-loop-optimizers/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/06-training-loop-optimizers/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/06-training-loop-optimizers/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write a training loop with an honest validation<br>• find a good learning rate in one short run<br>• compare SGD, momentum and Adam fairly<br>• use learning-rate schedules, and choose a batch size |
| **Before you start** | [M11-05 PyTorch basics](../05-pytorch-basics/), [M03-08 SGD, momentum, Adam](../../../01-math/03-calculus/08-sgd-momentum-adam/) |
| **Time** | about 80 minutes for the lesson, 100 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT licence, 30 MB, downloaded once) |

## The picture

![The loss while the learning rate grows from 0.00001 to about 0.5. On the left nothing happens, then the loss falls from 2.3 to 0.8, then it explodes. A green band marks good rates, 3 to 10 times below the lowest point.](images/one-short-run-finds-the-rate.png)

*The learning-rate finder: raise the rate after every step, watch the loss, and choose a rate clearly before the lowest point.*

## Why it matters

The network is only half of the story. The same network, trained with a poor learning rate, looks useless. Most papers in deep learning contain a paragraph on the "training recipe". After this lesson, you can read it, and write your own.

## Intuition

You walk down a mountain in thick fog and feel only the slope under your feet. With **tiny steps**, you're still walking at midnight. With **giant steps**, you jump from one side of the valley to the other. A good plan: long strides as long as the way is long, and small steps when you're near the hut.

**Momentum** is a heavy ball instead of a walker. **Adam** wears special boots: every step has about the same length, on a steep slope as on a gentle one.

## Definitions

| Term | Meaning |
|---|---|
| training / validation / test set | for the slopes / for your decisions / for the final result, used once |
| learning rate $\eta$ | the length of the steps |
| step, round (epoch) | one update of the weights; once through all training examples |
| schedule | a plan for how the learning rate changes |
| warm-up | a short phase at the start with a rising learning rate |
| overfitting | the training loss falls, the validation loss rises |

| Optimizer | Step | Start with |
|---|---|---|
| SGD | $w \leftarrow w - \eta g$ | the rate finder |
| + momentum | $v \leftarrow 0.9 v + g,\; w \leftarrow w - \eta v$ | about a tenth of SGD's rate |
| Adam, AdamW | $w \leftarrow w - \eta \, \hat m / (\sqrt{\hat s} + \epsilon)$ | 0.001 |

## Results from the lesson

All with the same network (109,386 weights) and 20,000 training pictures:

| Experiment | Right on the validation set |
|---|---|
| momentum, 4 rounds, worst and best of 5 learning rates | 81% and 86% |
| best rate for SGD, momentum, Adam, 4 rounds | 86.2%, 85.7%, 85.8% |
| 12 rounds: constant rate | about 87% |
| 12 rounds: stairs, cosine, warm-up and down | 88.1%, 88.4%, 88.6% |
| the chosen recipe on new pictures | 87.2% |

![Three charts for four learning-rate plans: the plans themselves, the training loss and the validation loss. The constant rate ends with the highest validation loss, about 0.40; the three falling plans end near 0.35.](images/first-run-then-tiptoe.png)

*First run, then tiptoe: every plan that ends with small steps beats the constant learning rate.*

## The playground

| Section | What you do |
|---|---|
| Race through a ravine | watch three optimizers (works without a kernel) |
| The real landscape in 3D | rotate the loss of a network with three walks (works without a kernel) |
| The learning-rate finder | choose a rate, see its training (works without a kernel) |
| Schedules | compare five plans (works without a kernel) |
| How shaky is a batch? | change the batch size, see the slopes spread |
| Your own recipe | choose everything yourself |
| **The race, live** | press ▶ and train three optimizers side by side |
| Quiz | seven questions |

## Exercises

1. Counting steps.
2. Warm-up plus cosine, the recipe of language models.
3. An honest validation in batches.
4. Read the finder automatically.
5. Your own Adam, compared with PyTorch's.
6. Challenge: the best training for a fixed budget.

## The loop

```mermaid
flowchart TD
    S["start: random weights"] --> B["next batch"] --> F["forward, loss"] --> K["backward"] --> O["optimizer step<br>schedule step"] --> R{"round finished?"}
    R -->|no| B
    R -->|yes| V["validate:<br>eval mode, no slopes"] --> Q{"validation loss<br>still falling?"}
    Q -->|yes| B
    Q -->|no| E["stop, take the best weights,<br>test ONCE"]
```

<details>
<summary><b>Deep dive: why the noise of small batches demands smaller steps at the end</b></summary>

Take the simplest valley, $L = \frac{a}{2} w^2$, and a slope with noise: $g = a w + \xi$, where $\xi$ has the mean 0 and the variance $\sigma^2 / B$ for batches of size $B$. One step of SGD:

$$w' = (1 - \eta a) \, w - \eta \xi \quad\Rightarrow\quad E[w'^2] = (1 - \eta a)^2 E[w^2] + \eta^2 \frac{\sigma^2}{B}.$$

After many steps, both sides are equal. Solve for $E[w^2]$:

$$E[w^2] = \frac{\eta}{a (2 - \eta a)} \cdot \frac{\sigma^2}{B} \approx \frac{\eta}{B} \cdot \frac{\sigma^2}{2a}.$$

With a constant rate, you never arrive. You keep dancing around the lowest point, at a distance that depends on $\eta / B$. So there are two ways to get closer: lower the learning rate, or raise the batch size. And if you change both by the same factor, the dance stays the same: that's the **linear scaling rule**.

</details>

## Summary

- Training set for the slopes, validation set for decisions, test set once.
- The learning rate is the most important knob. The finder shows its useful range.
- With well-chosen rates, the optimizers end close together. Adam needs the least tuning.
- Lower the learning rate during the training.
- Small batches: many shaky steps. Large ones: few calm steps.
- Batch size and learning rate belong together.

## Further reading

- Leslie Smith (2015), [Cyclical learning rates for training neural networks](https://arxiv.org/abs/1506.01186): the rate finder.
- Diederik Kingma, Jimmy Ba (2014), [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980).
- Hao Li and others (2017), [Visualizing the loss landscape of neural nets](https://arxiv.org/abs/1712.09913).
- Priya Goyal and others (2017), [Accurate, large minibatch SGD](https://arxiv.org/abs/1706.02677): linear scaling and warm-up.
- Google, [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook).

## Navigation

← Previous: [M11-05 PyTorch basics](../05-pytorch-basics/) · ↑ [M11 Neural Network Foundations](../) · Next: [M11-07 Regularization](../07-regularization/) →
