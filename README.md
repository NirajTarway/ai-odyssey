# AI Odyssey: From Zero to AI

*A free, hands-on journey through data science and AI: from your first line of Python to building LLM-powered agents.*

> 🚧 **Work in progress.** New lessons are added all the time, in order. Lessons marked *planned* are placeholders.

## Who it's for

Complete beginners. No coding or advanced maths needed: each part builds on the previous one, and every lesson lists exactly what you need to know first.

## How it works

- **Learn by doing.** Every lesson works through a real dataset in a Jupyter notebook.
- **See it, then play with it.** Static plots explain each idea. Interactive plots, with sliders and 3D views you can rotate, let you explore it. In the machine learning and deep learning parts, you can press ▶ and watch models learn: a line finds its slope, a forest grows, a network goes forward, backward, and gets tested.
- **Intuition first.** The maths is kept simple. Derivations are in optional "deep dive" sections.
- **Every notebook runs on its own.** Open any lesson directly in Google Colab, with nothing to install, or run it locally.
- **Free.** Everything runs on a normal laptop or free Colab. Paid AI APIs are always optional.

Each lesson folder contains:

| File | What it's for |
|---|---|
| `README.md` | The concept explained: why it matters, intuition, formula, optional deep dive |
| `lesson.ipynb` | Step-by-step walkthrough on real data |
| `interactive.ipynb` | Sliders and 3D plots to explore the idea yourself |
| `exercises.ipynb` | Practice, from easy to challenging |
| `solutions.ipynb` | Worked solutions |

## Learning path

```mermaid
flowchart LR
    P0["0 · Foundations<br>Python"] --> P1["1 · Math<br>statistics, linear algebra, calculus"]
    P1 --> P2["2 · Data science<br>wrangling, charts, features"]
    P2 --> P3["3 · Machine learning<br>models that learn from tables"]
    P3 --> P4["4 · Deep learning<br>vision, text, images"]
    P4 --> P5["5 · LLMs and AI<br>RAG, fine-tuning, agents"]
    P5 --> P6["6 · Production<br>deploy and monitor"]
```

<!-- progress -->
**128 of 172 lessons are ready.** Modules without a note are complete.

| Part | Modules |
|---|---|
| [0 · Foundations](00-foundations/) | [M00 Python for Data Science](00-foundations/00-python/) |
| [1 · Math](01-math/) | [M01 Statistics & Probability](01-math/01-statistics/) · [M02 Linear Algebra](01-math/02-linear-algebra/) · [M03 Calculus & Optimization](01-math/03-calculus/) · [*capstone*](01-math/capstone/) |
| [2 · Data Science](02-data-science/) | [M04 Data Wrangling & SQL](02-data-science/04-data-wrangling/) · [M05 EDA & Visualization](02-data-science/05-eda-viz/) · [M06 Feature Engineering](02-data-science/06-feature-engineering/) · [*capstone*](02-data-science/capstone/) |
| [3 · Machine Learning](03-machine-learning/) | [M07 ML Foundations](03-machine-learning/07-ml-foundations/) · [M08 Supervised Learning](03-machine-learning/08-supervised/) · [M09 Unsupervised Learning](03-machine-learning/09-unsupervised/) · [M10 Applied ML & Ethics](03-machine-learning/10-applied-ml/) · [*capstone*](03-machine-learning/capstone/) |
| [4 · Deep Learning](04-deep-learning/) | [M11 Neural Network Foundations](04-deep-learning/11-nn-foundations/) · [M12 Computer Vision](04-deep-learning/12-cnn-vision/) · [M13 Sequences & Transformers](04-deep-learning/13-sequence-models/) *(5 of 7 ready)* · [M14 Generative Models](04-deep-learning/14-generative/) *(planned)* · [*capstone*](04-deep-learning/capstone/) *(planned)* |
| [5 · LLMs & AI](05-llms-ai/) | [M15 NLP & LLM Basics](05-llms-ai/15-nlp-llm/) *(planned)* · [M16 Prompting & RAG](05-llms-ai/16-prompt-rag/) *(planned)* · [M17 Reinforcement Learning](05-llms-ai/17-rl/) *(planned)* · [M18 Fine-tuning & Alignment](05-llms-ai/18-fine-tuning/) *(planned)* · [M19 Agentic AI](05-llms-ai/19-agents/) *(planned)* · [*capstone*](05-llms-ai/capstone/) *(planned)* |
| [6 · Production](06-production/) | [M20 MLOps & Deployment](06-production/20-mlops/) *(planned)* · [*capstone*](06-production/capstone/) *(planned)* |
<!-- /progress -->

Already know Python? Take the [self-check quiz](00-foundations/00-python/08-self-check-quiz/) at the end of Part 0 and skip ahead. For other shortcuts, see the routes in the [learning map](docs/learning-map.md).

## A taste

| | |
|---|---|
| [![Three fits to the same points: too simple, about right and too flexible.](03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/images/under-and-overfitting.png)](03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/) | [![Arrows pointing uphill on a contour map.](01-math/03-calculus/04-partial-derivatives-gradients/images/gradient-arrows.png)](01-math/03-calculus/04-partial-derivatives-gradients/) |
| *Too simple, about right, too flexible: [why models overfit](03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/)* | *The arrow that points uphill: [gradients](01-math/03-calculus/04-partial-derivatives-gradients/)* |
| [![A portrait rebuilt from 1, 5, 20, 50 and 512 layers.](01-math/02-linear-algebra/08-svd-and-pca/images/photo-in-layers.png)](01-math/02-linear-algebra/08-svd-and-pca/) | [![Average house prices form a bell curve as samples grow.](01-math/01-statistics/16-lln-and-clt/images/averages-become-normal.png)](01-math/01-statistics/16-lln-and-clt/) |
| *A photo from 7% of its numbers: [SVD](01-math/02-linear-algebra/08-svd-and-pca/)* | *Averages become normal: [the central limit theorem](01-math/01-statistics/16-lln-and-clt/)* |

## Study aids

| | |
|---|---|
| [Learning map](docs/learning-map.md) | how the modules connect, routes for different learners, a weekly rhythm, and other free courses to combine with this one |
| [Slides](slides/) | one PDF per module: a figure and the key points for every lesson, for revision or teaching |
| [Decision guides](docs/decision-guides.md) | which summary, chart, statistical test, metric or model? Five flowcharts |
| [Glossary](docs/glossary.md) | every key term in one sentence, with the lesson that explains it |

## Getting started

- **Easiest:** open any lesson notebook and click **Open in Colab**.
- **Locally:** see [SETUP.md](SETUP.md).

## Licence

- **Code** (code cells, scripts): [MIT](LICENSE)
- **Written content** (text, explanations, figures): [CC BY 4.0](LICENSE-CONTENT.md)
- **Datasets** keep their own licences. See [docs/datasets.md](docs/datasets.md).
