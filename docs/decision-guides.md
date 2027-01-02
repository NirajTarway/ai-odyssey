# Decision guides

Five one-page maps for the questions that come up in every project. Each box links back to a lesson in the table below it. They are starting points, not laws: look at your data first.

- [Which summary and spread?](#which-summary-and-spread)
- [Which chart?](#which-chart)
- [Which statistical test?](#which-statistical-test)
- [Which metric?](#which-metric)
- [Which model first?](#which-model-first)

## Which summary and spread?

```mermaid
flowchart TD
    A{"What kind of data?"} -->|"names, no order"| M["Mode<br/>+ share of each category"]
    A -->|"ordered labels"| MED["Median<br/>+ count of each level"]
    A -->|"numbers"| B{"Long tail or outliers?"}
    B -->|"no"| C["Mean ± standard deviation"]
    B -->|"yes"| D{"Does the total matter?<br/>(budget, revenue)"}
    D -->|"no"| E["Median and IQR"]
    D -->|"yes"| F["Mean, and show the median too"]
```

| Lessons | |
|---|---|
| Kinds of data | [M01-01](../01-math/01-statistics/01-types-of-data/) |
| Mean, median, mode | [M01-02](../01-math/01-statistics/02-mean-median-mode/) |
| Standard deviation, IQR | [M01-03](../01-math/01-statistics/03-spread-variance-std-iqr/) |
| Long tails, outliers | [M01-04](../01-math/01-statistics/04-skewness/), [M04-05](../02-data-science/04-data-wrangling/05-detecting-handling-outliers/) |

## Which chart?

```mermaid
flowchart TD
    Q{"What is the question?"} -->|"compare amounts"| A["Bar or dot chart,<br/>sorted by value"]
    Q -->|"how are values spread?"| B{"One group or several?"}
    B -->|"one"| B1["Histogram or ECDF"]
    B -->|"several"| B2["Box or violin plots,<br/>with the points shown"]
    Q -->|"are two numbers related?"| C{"Many overlapping points?"}
    C -->|"no"| C1["Scatter plot"]
    C -->|"yes"| C2["Hexbin, or transparent points"]
    Q -->|"change over time?"| D["Line chart"]
    Q -->|"parts of a whole?"| E{"More than three parts?"}
    E -->|"no"| E1["Pie, or one stacked bar"]
    E -->|"yes"| E2["Sorted bars of shares"]
```

| Lessons | |
|---|---|
| Choosing a chart | [M05-04](../02-data-science/05-eda-viz/04-choosing-right-chart/) |
| Making it clear and honest | [M05-05](../02-data-science/05-eda-viz/05-visualization-best-practices/) |
| When 3D helps | [M05-07](../02-data-science/05-eda-viz/07-3d-visualization/) |

## Which statistical test?

```mermaid
flowchart TD
    A{"What do you compare?"} -->|"averages"| B{"How many groups?"}
    A -->|"counts of categories"| X{"Expected counts all ≥ 5?"}
    X -->|"yes"| X1["Chi-square test"]
    X -->|"no"| X2["Fisher's exact test (2 × 2)<br/>or a permutation test"]
    B -->|"one group vs a fixed value"| C["One-sample t-test"]
    B -->|"two"| D{"Same people or things<br/>measured twice?"}
    B -->|"three or more"| E["ANOVA, then Tukey<br/>(ranks: Kruskal-Wallis)"]
    D -->|"yes"| D1["Paired t-test<br/>(ranks: Wilcoxon signed-rank)"]
    D -->|"no"| D2["Welch's t-test<br/>(ranks: Mann-Whitney)"]
    A -->|"any other statistic"| R["Bootstrap interval or<br/>permutation test"]
```

Use the rank version for ordinal data, or for small samples with outliers or strong skew. It answers a slightly different question: does one group *tend* to give larger values? Whatever you choose, report the effect size with a confidence interval, and correct for multiple comparisons if you run many tests.

| Lessons | |
|---|---|
| t-tests, chi-square, ANOVA | [M01-24](../01-math/01-statistics/24-t-tests-chi-square-anova/) |
| Rank tests | [M01-25](../01-math/01-statistics/25-non-parametric-tests/) |
| Bootstrap and permutation | [M01-27](../01-math/01-statistics/27-bootstrapping-permutation-tests/) |
| Many tests at once | [M01-26](../01-math/01-statistics/26-multiple-comparisons/) |

## Which metric?

```mermaid
flowchart TD
    A{"What do you predict?"} -->|"a number"| B{"Are big errors<br/>especially bad?"}
    B -->|"yes"| B1["RMSE"]
    B -->|"no, or outliers"| B2["MAE"]
    A -->|"a category"| C{"What will you use?"}
    C -->|"the probability itself"| C1["Log loss"]
    C -->|"only the ranking"| C2{"Are positives rare?"}
    C2 -->|"yes"| C3["Average precision<br/>(PR curve)"]
    C2 -->|"no"| C4["ROC AUC"]
    C -->|"a yes/no decision"| D{"Which mistake costs more?"}
    D -->|"false alarms"| D1["Precision"]
    D -->|"misses"| D2["Recall"]
    D -->|"both matter"| D3["F1, or the total cost"]
    D -->|"equal, balanced classes"| D4["Accuracy"]
```

Always compare with a baseline: the mean or median for numbers, the majority class for categories.

| Lessons | |
|---|---|
| Regression metrics | [M07-05](../03-machine-learning/07-ml-foundations/05-regression-metrics/) |
| Classification metrics | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |

## Which model first?

```mermaid
flowchart TD
    Z["Baseline: DummyClassifier<br/>or DummyRegressor"] --> A{"Do you have labels?"}
    A -->|"yes, numbers"| B["Ridge regression"]
    A -->|"yes, categories"| C["Logistic regression"]
    A -->|"no"| U["Clustering or PCA"]
    B --> D{"Good enough for<br/>the decision?"}
    C --> D
    D -->|"yes"| E["Stop: simple models are<br/>easy to explain and run"]
    D -->|"no, tabular data"| F["Random forest, then<br/>gradient boosting"]
    D -->|"no, images, sound or text"| G["A pretrained neural network"]
```

| Lessons | |
|---|---|
| The workflow and baselines | [M07-02](../03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/) |
| Ridge | [M08-02](../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| Logistic regression | [M08-03](../03-machine-learning/08-supervised/03-logistic-regression/) |
| Straight cuts and kernels | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| A model people can read | [M08-07](../03-machine-learning/08-supervised/07-decision-trees/) |
| Random forest | [M08-08](../03-machine-learning/08-supervised/08-bagging-random-forests/) |
| Gradient boosting | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| Rare classes: fraud, disease, failures | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |
| No labels: groups with k-means | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| No labels: trees, crowds and noise | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| No labels: overlapping groups, with probabilities | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| Too many columns: compress or draw a map | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| Rare, strange cases without labels | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| What is bought together | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| The next days, weeks or months of a series | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| Which items to show to whom | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| Why a model predicts what it predicts | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| Whether a model treats groups fairly | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| Whether to build or launch a model at all | [M10-05: the checklist](../03-machine-learning/10-applied-ml/05-ethics-case-studies/) |
| Photos, with few labels | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/): a pretrained network |
| Finding or counting things in photos | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/): detection or segmentation |
| Why does the network say this? | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/): Grad-CAM, then cover the hot places |
| Text or measurements in order | [M13-01](../04-deep-learning/13-sequence-models/01-rnns/): start with counting or lags, then a recurrent network |
| Long sequences with a recurrent network | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/): LSTM or GRU, never a plain RNN; forget gate near "keep" |
| Text, but few labelled examples | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/): start with pretrained word vectors; with thousands of examples, compare with counting words |
| Sort texts by topic or opinion | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/): first TF-IDF with logistic regression. It's the ruler for everything larger |
| Know what a text costs, or whether it fits into a model | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/): count tokens with the model's own tokenizer. Other languages can need several times as many |
| Choose between a base model and an assistant | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/): assistants answer, base models continue. Use an assistant only with its own chat form |
| Text to text (translate, normalise) | [M13-04](../04-deep-learning/13-sequence-models/04-attention/): never without attention; for real languages, a pretrained transformer |
| Understanding or writing? | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/): encoder for understanding (classify, search), decoder for writing, both together for translating |
| Which temperature for writing? | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/): low (0 to 0.3) for facts and code, about 0.7 to 1 for ideas and stories; add top-k or top-p against rare slips |
| Set temperature, top-k and top-p | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/): 0 to 0.2 for facts and extraction; 0.6 to 0.8 with top-p 0.9 to 0.95 for chats; 0.8 to 1 for stories. Turn one knob at a time |
| Choose a local model | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/): file at most two thirds of your memory; Q4_K_M; rather a larger model than more bits; set `num_ctx` for long texts |
| Use a hosted model | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/): the key in an environment variable; a spending limit first; the smallest model that passes your own test; check `stop_reason` and `usage`; try again only after 429 and 500 upwards |
| Trust an answer of a language model? | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/): ask what happens if it's wrong, and who will notice; rare, new and private things need the text in the prompt; test with your own questions and several wordings; in medicine, law and money, a person who knows the subject checks every answer |
| Improve a prompt | [M16-01](../05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/): build a test with known solutions first; then a clear task, context, solved examples and a fixed form, one change at a time; read the mistakes; keep messages for a final exam |
| Get reliable answers for a program | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/): several steps of thinking: steps first, then the answer; fields: JSON checked with pydantic; exact numbers: the model reads, Python calculates; long jobs: a chain of small steps; text from strangers: checks in code and few rights, not only warnings |
| Search in your own texts | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/): same words, codes and names: word search (BM25); other words or other languages: embeddings (multilingual model); both: combine ([M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/)); always measure a limit for "nothing found" |
| Store and search many vectors | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/): up to about 100,000 texts that rarely change: exact search (NumPy, FAISS flat); changes and filters: a small database (Chroma) or pgvector; millions: HNSW on a server; little memory: quantization; always measure the recall, and filter inside the database |
| Answers from your own documents | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/): RAG with chunks of 60 to 120 words and about four of them in the prompt; write 30 to 50 questions with known answers first; if the answer isn't in the chunks, repair the search, otherwise the prompt or the model; the program shows the source, not the model |
| A RAG search that misses too much | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/): look at the missed questions first; codes and names: add a search by words (BM25); other words than the documents: search by meaning; then a reranker on the best 10 of both; follow-up questions: rewrite them; small models: two good chunks instead of eight; no answer in the documents: a limit for the score plus a careful rule in the prompt |
| How good is my LLM application? | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/): a fixed test set, also with questions that have no answer; search: found@k, recall@k, MRR; answers: right, supported, relevant; a model as judge only after you've compared it with verdicts that you trust (kappa); after every change: count the fixed and the broken questions, use the sign test and read the broken ones |
| Prompt, RAG or fine-tuning? | [M18-01](../05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/): test a clear prompt first; facts missing: a few pages into the prompt, otherwise RAG; a fixed list of labels: embeddings with a logistic regression; form or style wrong although the prompt shows examples: fine-tuning, with hundreds of examples and many requests; facts and form: both; always test with new wordings, and test old skills after a training |
| How do I fine-tune on my graphics card? | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/): full training needs about 16 GB per billion weights, LoRA 2, QLoRA 0.7 to 0.9, plus a few GB for the texts; start with rank 8 or 16, alpha twice the rank, all linear layers; test two or three learning rates before you change the rank; test old skills with the adapter on |
| Photos: CNN or transformer? | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/): few photos: a frozen pretrained model plus a simple classifier; training from zero: a CNN, unless you have millions |
| Short codes for pictures, a map, or an alarm for the unusual | [M14-01](../04-deep-learning/14-generative/01-autoencoders/): PCA first; an autoencoder for very short codes and for pictures |
| Inventing pictures | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/): a VAE is quick and easy to train, but blurry; for sharp pictures, use a pretrained diffusion model |
| Sharp pictures in one step, or a way to train without writing down the loss | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/): a GAN; hard to balance, so check the pictures and their variety, not the loss |
| Sharp and varied pictures, with a calm training; or changing and repairing pictures | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/): a diffusion model; it needs 10 to 50 runs per picture. For pictures from sentences, take a pretrained one |
| Comparing models fairly | [M07-07](../03-machine-learning/07-ml-foundations/07-cross-validation/) |
