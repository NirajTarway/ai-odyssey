# Learning map and study plans

## How the modules connect

An arrow means "you will use this there". Solid boxes are ready; dashed boxes are being written.

```mermaid
flowchart TD
    M00["M00 Python"] --> M01["M01 Statistics"]
    M00 --> M02["M02 Linear algebra"]
    M00 --> M04["M04 Data wrangling and SQL"]
    M02 --> M03["M03 Calculus"]
    M01 --> M05["M05 EDA and visualization"]
    M04 --> M05
    M05 --> M06["M06 Feature engineering"]
    M02 --> M06
    M06 --> M07["M07 ML foundations"]
    M01 --> M07
    M07 --> M08["M08 Supervised learning"]
    M03 --> M08
    M08 --> M09["M09 Unsupervised learning"]
    M08 --> M10["M10 Applied ML and ethics"]
    M08 --> M11["M11 Neural networks"]
    M11 --> M12["M12 Computer vision"]
    M11 --> M13["M13 Sequences, transformers"]
    M12 --> M14["M14 Generative models"]
    M13 --> M15["M15 NLP and LLMs"]
    M15 --> M16["M16 Prompting and RAG"]
    M11 --> M17["M17 Reinforcement learning"]
    M16 --> M18["M18 Fine-tuning, alignment"]
    M17 --> M18
    M16 --> M19["M19 Agentic AI"]
    M08 --> M20["M20 MLOps, deployment"]
    classDef soon stroke-dasharray: 5 5
    class M14,M15,M16,M17,M18,M19,M20 soon
```

## Pick a route

| You are... | Route through what is ready today |
|---|---|
| **new to everything** | M00 → M01 (lessons 1-10, 13, 14, 16, 20-24) → M04 → M05 → M02 → M03 → M06 → M07 → M08 → M09 → M10 → M11 → M12 → M13. Come back for the rest of M01 when a lesson links to it |
| **a programmer who wants ML** | the [M00 self-check quiz](../00-foundations/00-python/08-self-check-quiz/) → M01 (1-7, 10, 16, 22, 23) → M02 (1-3, 6-8) → M03 (2, 4, 7) → M07 → M08 → M11 → M12 or M13 |
| **an analyst who wants better analysis** | M04 → M05 → M01 (8, 20-28) → M06 |
| **revising for an interview** | the slides of each module → the [decision guides](decision-guides.md) → the quiz sections in the playground notebooks → the challenge exercises |

## A weekly rhythm that works

One lesson takes about two hours: roughly one for the walkthrough and one for the exercises. At three lessons a week, M00 to M07 take about seven months; at five a week, about four.

1. **Read** the lesson's README (10 minutes). Stop at the intuition and say it back in your own words.
2. **Run** `lesson.ipynb`. Before each cell, predict what it will print.
3. **Play** with `interactive.ipynb` until you can predict what a slider will do.
4. **Try** the exercises *without* the solutions. Being stuck for ten minutes is part of learning.
5. **Return** a week later and explain the summary from memory. Recalling something teaches more than reading it again.

## Other excellent free resources

We compared this course's syllabus with these. Use them for a second explanation, a video, or more depth.

| Resource | Good for |
|---|---|
| [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) | short videos and visual exercises alongside M07 to M10 |
| [scikit-learn MOOC (Inria)](https://inria.github.io/scikit-learn-mooc/) | more practice with pipelines, tuning and trees, alongside M07 and M08 |
| [ML for Beginners (Microsoft)](https://github.com/microsoft/ML-For-Beginners) | project-style lessons with quizzes |
| [Stanford CS229](https://cs229.stanford.edu/) | the full mathematics behind M08 and M09 |
| [An Introduction to Statistical Learning](https://www.statlearning.com) | the standard free textbook for M07 to M09 |
| [Seeing Theory (Brown University)](https://seeing-theory.brown.edu/) | animated probability, alongside M01 |
| [Dive into Deep Learning](https://d2l.ai/) | deep learning with code, alongside Part 4 |
