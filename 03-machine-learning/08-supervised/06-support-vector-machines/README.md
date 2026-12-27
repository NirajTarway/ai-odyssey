# Support Vector Machines

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 6 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/06-support-vector-machines/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/06-support-vector-machines/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/06-support-vector-machines/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/06-support-vector-machines/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • find the **widest street** between two groups and its **support vectors**<br>• allow exceptions with the **soft margin**, and set their price $C$<br>• train a linear SVM **from scratch** with the hinge loss<br>• draw curved boundaries with the **kernel trick**<br>• rebuild an RBF prediction by hand, and choose $\gamma$<br>• decide when a straight cut is enough |
| **Before you start** | [M02-02 Dot product, norms](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/), [M03-07 Gradient descent](../../../01-math/03-calculus/07-gradient-descent/), [M08-03 Logistic regression](../03-logistic-regression/), [M08-04 k-nearest neighbours](../04-k-nearest-neighbours/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Iris (150 flowers), breast cancer (569 tumours), handwritten digits (1,797 images) and synthetic shapes. All are part of scikit-learn: nothing to download |

## The picture

![Scatter plot of setosa and versicolor irises by petal length and width. A black line runs between them with a dashed edge on each side; one circled flower touches each edge.](images/widest-street.png)

*The widest street that fits between the two species. Only the two circled flowers hold it in place: remove the other 98 and nothing changes.*

## Why it matters

Many lines can separate two groups. The support vector machine picks the one in the middle of the widest gap, so that a new case has to be quite unusual to land on the wrong side. With a kernel, the same method draws circles and islands without ever computing extra features. SVMs were among the strongest classifiers before deep learning, and they remain a good choice for small and medium-sized data. The idea of comparing a new case with stored examples also comes back later in the course.

## Intuition

Two villages, and you have to build a road between them. You make it as wide as possible: it grows until it touches a house on each side. Those few houses decide where the road runs. Build ten more houses far behind them and nothing changes. The road is the **margin**, and the houses it touches are the **support vectors**.

If the villages overlap, no road fits. So you allow some houses to stand on the road, at a price per house that grows with how far they stick out. Cheap exceptions give a wide road, expensive ones a narrow one that suits a few houses at the border.

And if one village surrounds the other? Put the inner village in a valley and the outer one on the hills around it. Now a flat sheet at half height separates them. That's the **kernel trick**, except that the kernel never needs to build the landscape.

## Definition and formula

$$\text{minimise} \quad \underbrace{\tfrac{1}{2}\lVert w \rVert^2}_{\text{wide street}} + C \sum_i \underbrace{\max(0, \; 1 - y_i f(x_i))}_{\text{hinge loss of point } i} \qquad \text{with} \quad f(x) = w \cdot x + b$$

| Symbol | Meaning |
|---|---|
| $f(x)$ | the score: its sign is the predicted class; 0 on the line, ±1 at the edges of the street |
| $y_i$ | the true class, written as −1 or +1 |
| $2 / \lVert w \rVert$ | the width of the street |
| $C$ | the price of an exception; a **small** $C$ is **strong** regularisation |

With a kernel $K$, the score becomes a weighted vote of the support vectors:

$$f(x) = \sum_{i \,\in\, \text{support vectors}} \alpha_i y_i \, K(x_i, x) + b, \qquad K_{\text{RBF}}(a, b) = e^{-\gamma \lVert a - b \rVert^2}$$

Each weight $\alpha_i$ lies between 0 and $C$. A larger $\gamma$ makes a vote fade faster with distance.

## Results from the lesson

| Topic | Finding |
|---|---|
| setosa or versicolor | the street is 1.30 cm wide and held by 2 of 100 flowers; the other 98 can be removed |
| the price $C$ (overlapping species) | $C$ = 0.01, 1, 100: street 3.23, 0.64, 0.22 cm wide, with 94, 24, 12 support vectors |
| from scratch | twelve lines of NumPy match scikit-learn to three decimals |
| ring and centre | a line gets 55% right, a plane after lifting 100% |
| gamma (half-moons) | $\gamma$ = 100 raises training accuracy to 0.970, lowers test accuracy to 0.865, and makes 189 of 200 points support vectors |
| scaling (tumours, CV) | the RBF kernel misses 32 of 148 cancers on raw data, 8 after standardising |
| is a kernel worth it? | not here: linear SVM 0.982, tuned RBF 0.982, logistic regression 0.985 |

![A 3D scatter plot. Red points sit at the bottom of a bowl, blue points form its rim, and a flat grey plane passes between them.](images/lift-the-ring.png)

*The kernel trick, made visible. Flat on the floor, no line separates the centre from the ring. Lift each point by its squared distance from the centre, and a flat plane does it.*

## The playground

| Section | What you do |
|---|---|
| Lift the ring | raise a flat ring into 3D until a plane separates it (works without a kernel) |
| The street and C | slide $C$ and watch the street narrow and tilt (works without a kernel) |
| Place a flower | add one flower: does the street move? |
| The landscape and gamma | rotate the decision surface while $\gamma$ grows (works without a kernel) |
| C and gamma together | tune both and compare training and test scores |
| **The street finds its place, live** | press ▶ and watch the street turn, widen and rest on a few points |
| Quiz: streets and kernels | seven questions |

("Without a kernel" here means the notebook kernel: those charts work without running anything.)

## Exercises

1. Read the street: a flower 0.10 cm from the line.
2. The price of the street: who pays, and who is really wrong?
3. An RBF machine without `decision_function`.
4. Find the lift that turns a chessboard into two flat layers.
5. Gamma on handwritten digits: all but 4 of 450 right.
6. Challenge: miss at most 2 of 148 cancers with at most 10 false alarms.

## Choosing at a glance

| If... | Then |
|---|---|
| you start on a new problem | standardise, then try a linear SVM and logistic regression |
| straight cuts clearly fail, and you have up to some ten thousand rows | RBF kernel; tune $C$ and $\gamma$ together on log scales |
| nearly every point is a support vector | lower $\gamma$: the model may be memorising |
| hundreds of thousands of rows | `LinearSVC`, or tree ensembles |
| you need probabilities | `CalibratedClassifierCV`, or logistic regression |
| you predict a number | `SVR`: errors smaller than $\varepsilon$ cost nothing |

<details>
<summary><b>Deep dive: why only dot products are needed</b></summary>

For the best $w$, the slope of the objective is zero. A point outside the street contributes nothing to that slope, a point inside contributes $-C\, y_i x_i$, and a point exactly on an edge something in between. Setting the total to zero gives

$$w = \sum_i \alpha_i y_i x_i, \qquad 0 \le \alpha_i \le C$$

So the best $w$ is always a mix of the training points, with $\alpha_i = 0$ for every point clear of the street. Put this into the score and the training points only appear in dot products:

$$f(x) = w \cdot x + b = \sum_i \alpha_i y_i \, (x_i \cdot x) + b$$

The width term does the same: $\lVert w \rVert^2 = \sum_i \sum_j \alpha_i \alpha_j y_i y_j \, (x_i \cdot x_j)$. Replace every dot product by $K(x_i, x_j)$ and you've trained the same machine in the lifted space, without visiting it. This is called the **dual** form of the problem.

Not every function is a kernel. $K$ has to be the dot product of *some* lift, which means that the matrix of all $K(x_i, x_j)$ is symmetric and has no negative eigenvalues (Mercer's condition).

It also explains the cost: the dual has one unknown per training **point**, and the matrix has $n^2$ entries. That's fine for thousands of rows and slow for hundreds of thousands. It doesn't matter how many features the lift has, not even infinitely many, as with the RBF kernel.

</details>

## Summary

- An SVM separates two classes with the widest street. Only the support vectors, the points that touch it or stand in it, matter.
- The soft margin allows exceptions at a price $C$, through the hinge loss. A small $C$ gives a wide street and strong regularisation.
- A kernel gives the dot products of lifted points without lifting them. With the RBF kernel, $\gamma$ sets how far each vote reaches.
- Scale the features, tune $C$ and $\gamma$ together, and try a linear SVM first: on the tumour data it was as good as the best kernel.
- Scores aren't probabilities, and kernel SVMs slow down quickly beyond some ten thousand rows.

## Data and citation

- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179-188. (Iris)
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository, CC BY 4.0.
- Alpaydin, E., & Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- Corinna Cortes and Vladimir Vapnik (1995), Support-vector networks, *Machine Learning* 20, 273-297.
- Bernhard Boser, Isabelle Guyon and Vladimir Vapnik (1992), A training algorithm for optimal margin classifiers, *Proceedings of the Fifth Annual Workshop on Computational Learning Theory*, 144-152.
- scikit-learn, [Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., chapter 9 (free online).

## Navigation

← Previous: [M08-05 Naive Bayes](../05-naive-bayes/) · ↑ [M08 Supervised Learning](../) · Next: [M08-07 Decision trees](../07-decision-trees/) →
