# Glossary

470 terms in plain words, each with the lesson that explains it properly. Terms are added as new lessons are published.

[.](#.) · [1](#1) · [A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [X](#x) · [Z](#z)

## .

| Term | Meaning | Lesson |
|---|---|---|
| **.gitignore** | The list of files that Git should leave out, such as data and passwords. | [M00-07](../00-foundations/00-python/07-git-github/) |

## 1

| Term | Meaning | Lesson |
|---|---|---|
| **1 x 1 convolution** | A convolution that looks at one pixel only and mixes its channels. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |

## A

| Term | Meaning | Lesson |
|---|---|---|
| **accuracy** | The share of predictions that are right. Misleading when one class is much more common. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **activation function** | The last step of a neuron: it turns the weighted sum into the output, for example a hard step or a smooth curve. | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |
| **activation maximisation** | Changing a picture step by step until one channel of a network answers as strongly as possible. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **Adam** | An optimiser that combines momentum with a separate step size for each weight. | [M03-08](../01-math/03-calculus/08-sgd-momentum-adam/) |
| **AdamW** | Adam with a weight decay that is separate from the slopes; the usual optimizer for transformers. | [M11-06](../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/) |
| **adapter** | A small set of trained numbers that's added to a frozen model. You can take it off or swap it. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **adjusted Rand index** | A score for how well two groupings agree: 1 = identical, about 0 = no better than chance. | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **aliasing** | Jagged lines and false patterns that appear if a picture is shrunk without averaging. | [M12-01](../04-deep-learning/12-cnn-vision/01-images-tensors/) |
| **alternative hypothesis (H₁)** | The claim a test looks for evidence of: there is an effect. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |
| **analogy (word vectors)** | a is to b as c is to ...?, answered with b − a + c. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **anomaly detection** | Learning what is normal, in order to report what isn't; often without any labels. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **ANOVA** | A test of whether several group means could all be equal. | [M01-24](../01-math/01-statistics/24-t-tests-chi-square-anova/) |
| **answer relevance** | Does the answer respond to the question that was asked? | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **API key** | A secret text that tells a provider who is asking and who pays. It never belongs in the code. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |
| **approximate nearest neighbours (ANN)** | A search that looks only at a part of all vectors. It's fast, but it may miss some neighbours. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |
| **Apriori** | An algorithm that finds frequent sets step by step and counts a set only if all its parts are frequent. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **architecture** | The plan of a network: which layers, how wide, and how they're connected. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **artificial neuron** | A weighted sum of the inputs plus a bias, followed by an activation function. | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |
| **association rule** | "If A is in the basket, then B often is, too", judged by support, confidence and lift. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **attention** | A soft lookup: compare a query with all keys, and mix the values by how well the keys fit. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **attention map** | The attention weights as a picture: which output looks at which input. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **autocorrelation** | The correlation of a series with a copy of itself, shifted by some steps (lags). | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **autoencoder** | A network that squeezes data into a short code and rebuilds it; the data is its own goal. | [M14-01](../04-deep-learning/14-generative/01-autoencoders/) |
| **autograd** | A program that records a calculation and computes all slopes of it with the chain rule. | [M11-03](../04-deep-learning/11-nn-foundations/03-backpropagation-step-by-step/) |
| **automation bias** | Trusting a machine's answer more than one's own judgement. | [M10-05](../03-machine-learning/10-applied-ml/05-ethics-case-studies/) |
| **average precision** | One number that summarises a precision-recall curve; useful when positives are rare. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |

## B

| Term | Meaning | Lesson |
|---|---|---|
| **backbone (body)** | All layers of a network that turn the input into a description; the head turns it into an answer. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |
| **background data** | The ordinary rows that a SHAP explanation compares a prediction with. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **backpropagation** | The chain rule applied from the loss back to the inputs, visiting each step once; it gives all slopes for about the price of a few forward passes. | [M11-03](../04-deep-learning/11-nn-foundations/03-backpropagation-step-by-step/) |
| **backpropagation through time** | Backpropagation through all steps of a recurrent network, from the last to the first. | [M13-01](../04-deep-learning/13-sequence-models/01-rnns/) |
| **backtest** | Repeating a forecast from many past dates, each time using only what was known then. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **bag of words** | A text turned into counts of its words, ignoring their order. | [M06-03](../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/) |
| **bagging** | Training many models on bootstrap samples of the rows and averaging their predictions. | [M08-08](../03-machine-learning/08-supervised/08-bagging-random-forests/) |
| **base model** | A language model after pretraining only: it continues texts, but doesn't answer questions. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **baseline** | The simplest possible prediction (the mean, the most common class). A model must beat it to be useful. | [M07-02](../03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/) |
| **batch** | A small group of examples that is processed in one step. | [M11-05](../04-deep-learning/11-nn-foundations/05-pytorch-basics/) |
| **batch normalisation** | A layer that standardises each neuron's output over the batch; makes deep networks easier to train. | [M11-07](../04-deep-learning/11-nn-foundations/07-regularization/) |
| **Bayes' theorem** | The rule for updating a probability with evidence: posterior ∝ likelihood × prior. | [M01-10](../01-math/01-statistics/10-conditional-probability-bayes/) |
| **Bernoulli distribution** | One trial with two outcomes, such as a single coin flip. | [M01-13](../01-math/01-statistics/13-discrete-distributions/) |
| **beta distribution** | A distribution over values between 0 and 1, often used for an unknown probability. | [M01-15](../01-math/01-statistics/15-more-distributions/) |
| **bias (of a neuron)** | The number added to the weighted sum; it shifts the decision line. | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |
| **bias (of an estimator)** | How far an estimate is from the truth on average over many samples. | [M01-21](../01-math/01-statistics/21-estimation-mle/) |
| **bias-variance trade-off** | Simple models miss patterns (bias); flexible ones chase noise (variance). Good models balance the two. | [M07-04](../03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/) |
| **BIC** | Bayesian information criterion: a model's lack of fit plus a fine for each number it learned; lower is better. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **bidirectional network** | Two recurrent networks, one reading from the left and one from the right. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |
| **binomial distribution** | The number of successes in a fixed number of independent yes/no trials. | [M01-13](../01-math/01-statistics/13-discrete-distributions/) |
| **BM25** | The standard search by words. Rare words count more, repeated words count less and less, and long texts get no advantage. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **bootstrap** | Resampling your own data with replacement to see how much a statistic would vary. | [M01-27](../01-math/01-statistics/27-bootstrapping-permutation-tests/) |
| **bottleneck** | The narrow middle of a network that everything must go through, so that only the typical survives. | [M14-01](../04-deep-learning/14-generative/01-autoencoders/) |
| **bounding box** | The smallest rectangle around an object, written as four numbers. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **box plot** | A chart of the median, the middle half and the possible outliers. | [M01-06](../01-math/01-statistics/06-percentiles-box-plots-z-scores/) |
| **BPE** | Byte-pair encoding: start with letters or bytes, and glue the most frequent pair of neighbours together, again and again. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |
| **branch** | In Git, a label on a commit that moves along with your work, so that you can try ideas beside the main line. | [M00-07](../00-foundations/00-python/07-git-github/) |
| **break-even point** | The number from which one choice becomes cheaper than another, for example an own model instead of a hosted one. | [M18-01](../05-llms-ai/18-fine-tuning/01-prompt-vs-rag-vs-fine-tune/) |
| **broadcasting** | NumPy's rule for combining arrays of different shapes. | [M00-04](../00-foundations/00-python/04-numpy-essentials/) |

## C

| Term | Meaning | Lesson |
|---|---|---|
| **calibration** | Adjusting a model so that its probabilities match real frequencies: of the cases it calls 70% likely, about 70% happen. | [M08-05](../03-machine-learning/08-supervised/05-naive-bayes/) |
| **candidate pool** | The passages that a fast search hands to the reranker. What isn't in the pool stays lost. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **catastrophic forgetting** | A network learns something new and loses what it could do before. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **categorical data** | Data that says which group something belongs to. | [M01-01](../01-math/01-statistics/01-types-of-data/) |
| **causal mask** | A table that hides the future: each place sees only itself and the past. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **cell (LSTM)** | The second memory of an LSTM; what is written there stays until a gate erases it. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |
| **central limit theorem** | Averages of many independent values are approximately normal, whatever the data's shape, if the variance is finite. | [M01-16](../01-math/01-statistics/16-lln-and-clt/) |
| **chain of thought** | Letting a language model write down its steps before the answer. The text is its scratch paper. | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/) |
| **chain rule** | The slope of a function inside a function is the product of the slopes. The basis of backpropagation. | [M03-03](../01-math/03-calculus/03-differentiation-rules-chain-rule/) |
| **channel** | One layer of a picture, for example the amount of red in each pixel. | [M12-01](../04-deep-learning/12-cnn-vision/01-images-tensors/) |
| **chat template** | The rule that turns a list of chat messages into the one text that the model reads. | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/) |
| **chi-square test** | Compares observed counts with the counts you would expect. | [M01-24](../01-math/01-statistics/24-t-tests-chi-square-anova/) |
| **chunk** | A small piece of a document, often 50 to 300 words, that a search treats as one unit. It should remember its document and page. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **citation (of an answer)** | The place in the sources that proves an answer. It's safer if the program finds it, not the model. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **class weights** | Counting mistakes on some classes more heavily during training, usually on the rare one. | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |
| **classifier-free guidance** | Exaggerating the difference between the guess with and without an order: the order counts more, and the variety falls. | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/) |
| **clustering** | Finding groups of similar cases in data without labels. | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **coefficient** | The weight a linear model gives to one feature. | [M08-01](../03-machine-learning/08-supervised/01-linear-regression/) |
| **Cohen's kappa** | How much two judges agree, beyond what luck would give: 1 is perfect, 0 is like throwing dice. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **cold start** | The problem that a recommender knows nothing yet about a new person or a new item. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **collaborative filtering** | Recommending what people with similar behaviour liked, without knowing anything about the items. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **collider** | A variable caused by two others. Controlling for it creates a false link between them. | [M01-08](../01-math/01-statistics/08-correlation-vs-causation/) |
| **commit** | A saved snapshot of a project, with a note, an author and an ID. | [M00-07](../00-foundations/00-python/07-git-github/) |
| **computational graph** | A calculation drawn as a network of simple steps. | [M11-03](../04-deep-learning/11-nn-foundations/03-backpropagation-step-by-step/) |
| **conditional generator** | A generator that is also told what it should draw, for example a kind or a sentence. | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/) |
| **conditional probability** | The probability of A among only the cases where B happened, written P(A given B). | [M01-10](../01-math/01-statistics/10-conditional-probability-bayes/) |
| **confidence (of a rule)** | Of the baskets with A, the share that also contain B. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **confidence interval** | A range made by a method that captures the true value in, say, 95% of repeated samples. | [M01-22](../01-math/01-statistics/22-confidence-intervals/) |
| **conformal prediction** | Using errors on held-out data to decide how wide a prediction range must be to cover, say, 80% of the cases. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **confounder** | A third variable that influences both of the others and distorts the link between them. | [M01-08](../01-math/01-statistics/08-correlation-vs-causation/) |
| **confusion matrix** | The table of right and wrong predictions for each class. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **contamination** | The share of cases an anomaly detector should report; you choose it, the algorithm doesn't find it out. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **content-based filtering** | Recommending items whose description resembles what a person liked before. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **context window** | The number of tokens that a language model can see at once. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **contextual anomaly** | An ordinary value at the wrong time or place, such as empty streets at noon. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **contrastive learning** | Training with pairs: the two partners of a pair move together, and all others move apart. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **convex function** | A bowl-shaped function: every local minimum is a global one. | [M03-06](../01-math/03-calculus/06-minima-maxima-convexity/) |
| **convolution** | Sliding a small table of weights over a picture; at each place, multiply and add up. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **correlation** | How tightly two variables follow a straight line, from −1 to +1. | [M01-07](../01-math/01-statistics/07-covariance-correlation/) |
| **cosine similarity** | How closely two vectors point the same way, whatever their lengths. | [M02-02](../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **counterfactual explanation** | The smallest change of the input that would change the decision. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **covariance** | How two variables move together, in the product of their units. | [M01-07](../01-math/01-statistics/07-covariance-correlation/) |
| **cross-attention** | Attention with queries from the decoder, and keys and values from the encoder. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **cross-entropy** | The average surprise when you expect one distribution and get another. The usual loss for classifiers. | [M01-19](../01-math/01-statistics/19-entropy-cross-entropy-kl/) |
| **cross-validation** | Training and testing on several different splits, then averaging the scores. | [M07-07](../03-machine-learning/07-ml-foundations/07-cross-validation/) |
| **curriculum learning** | Training from easy to hard examples. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |
| **curse of dimensionality** | With many features, data becomes sparse and every point is far from every other. | [M08-04](../03-machine-learning/08-supervised/04-k-nearest-neighbours/) |
| **CutMix** | Pasting a piece of one picture into another and mixing the labels by area. | [M12-04](../04-deep-learning/12-cnn-vision/04-data-augmentation/) |

## D

| Term | Meaning | Lesson |
|---|---|---|
| **data augmentation** | Random changes of the training data that keep the label true, such as flips and shifts. | [M12-04](../04-deep-learning/12-cnn-vision/04-data-augmentation/) |
| **data leakage** | Information in training that wouldn't be available at prediction time. It makes scores look too good. | [M06-04](../02-data-science/06-feature-engineering/04-scaling-and-data-leakage/) |
| **data type (uint8, float32)** | How a number is stored: uint8 holds whole numbers from 0 to 255, float32 holds decimal numbers. | [M12-01](../04-deep-learning/12-cnn-vision/01-images-tensors/) |
| **DataLoader** | The part of PyTorch that shuffles examples and packs them into batches. | [M11-05](../04-deep-learning/11-nn-foundations/05-pytorch-basics/) |
| **DBSCAN** | Clustering that follows dense crowds of points of any shape and marks loners as noise. | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| **DDIM** | A way back from the noise without new luck: the same start always leads to the same example, also in few steps. | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/) |
| **dead neuron** | A ReLU neuron that gives 0 for every example and therefore no longer learns. | [M11-08](../04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/) |
| **decision boundary** | The line or surface where a classifier switches from one class to another. | [M08-03](../03-machine-learning/08-supervised/03-logistic-regression/) |
| **decision tree** | A model that asks yes/no questions about one feature at a time and answers with the majority or mean of the group a case ends up in. | [M08-07](../03-machine-learning/08-supervised/07-decision-trees/) |
| **decoder** | The part of a network that writes the output, step by step. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **decoding** | Turning the chances of a language model into text, one token at a time. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **decomposition** | Splitting a time series into trend, season and rest. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **deepfake** | A generated picture or video that shows real people in things that never happened. | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/) |
| **demographic parity** | A fairness rule: every group gets a yes equally often. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **dendrogram** | A tree that shows which clusters merge, and at which distance. | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| **denoising autoencoder** | An autoencoder that gets a noisy input and must return the clean one. | [M14-01](../04-deep-learning/14-generative/01-autoencoders/) |
| **depthwise convolution** | Each channel gets its own kernel; the channels are mixed afterwards by a 1 x 1 convolution. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **derivative** | The slope of a function at one point: how fast the output changes with the input. | [M03-02](../01-math/03-calculus/02-derivatives/) |
| **determinant** | The factor by which a matrix stretches areas or volumes. Zero means it flattens space. | [M02-05](../01-math/02-linear-algebra/05-determinant-inverse-rank/) |
| **Dice score** | The overlap of two areas: twice the shared area divided by the sum of both areas. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **differencing** | Replacing the values of a series by their changes, to remove a trend. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **differential privacy** | Adding noise so that an answer looks nearly the same with and without any one person; epsilon sets how much. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **diffusion model** | A network that learns to see the noise in a spoiled example, and invents new ones by walking back from pure noise. | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/) |
| **dimensionality reduction** | Replacing many columns by a few that keep what matters. | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **discriminator** | The judge of a GAN: a network that scores an example as real or forged, and whose slopes teach the generator. | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/) |
| **domain shift** | The same task, but with another kind of data than in the training; most models get worse. | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/) |
| **dot product** | Multiply matching entries of two vectors and add up. | [M02-02](../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **dropout** | Switching off random neurons in each training step, so that no neuron relies on a single partner. | [M11-07](../04-deep-learning/11-nn-foundations/07-regularization/) |

## E

| Term | Meaning | Lesson |
|---|---|---|
| **early stopping** | Ending the training when the error on held-out data has not improved for a while. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **EASE** | A recommender that predicts each item from all others with ridge regression, solved with one formula. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **effect size** | How big a difference is, not just whether it's detectable. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |
| **eigenvector** | A direction that a matrix only stretches. The stretch factor is its eigenvalue. | [M02-07](../01-math/02-linear-algebra/07-eigenvalues-eigenvectors/) |
| **elastic net** | Linear regression with both the ridge and the lasso penalty. | [M08-02](../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| **ELBO** | Evidence lower bound: the lower limit of the chance of the data that a VAE pushes up. | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/) |
| **EM algorithm** | Fitting a model with hidden groups by alternating: guess the memberships, then update the parameters. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **embedding model** | A model that turns a text into a vector. It doesn't write texts, it only reads them. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **encoder** | The part of a network that reads the input and turns it into memories. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **ensemble** | Several models whose predictions are combined into one. | [M08-08](../03-machine-learning/08-supervised/08-bagging-random-forests/) |
| **entropy** | The average surprise of a random variable: how unpredictable it is. | [M01-19](../01-math/01-statistics/19-entropy-cross-entropy-kl/) |
| **epoch** | One pass through all the training data. | [M03-08](../01-math/03-calculus/08-sgd-momentum-adam/) |
| **equal opportunity** | A fairness rule: those who deserve a yes have the same chance in every group (equal true positive rates). | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **equalized odds** | A fairness rule: equal true positive and equal false positive rates in every group. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **estimator** | A recipe for guessing an unknown value from data. In scikit-learn, any object with `fit`. | [M01-21](../01-math/01-statistics/21-estimation-mle/) |
| **expected value** | The long-run average of a random variable. | [M01-11](../01-math/01-statistics/11-random-variables-expectation-variance/) |
| **exploding gradient** | The blame grows from layer to layer until the numbers overflow. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **exponential backoff** | Waiting before each new try, and doubling the waiting time after each failure, with a bit of randomness. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |
| **exponential distribution** | The waiting time between events that happen at a constant random rate. | [M01-14](../01-math/01-statistics/14-continuous-distributions/) |
| **exponential smoothing** | Forecasting with running averages in which old values fade away. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |

## F

| Term | Meaning | Lesson |
|---|---|---|
| **F1 score** | The harmonic mean of precision and recall. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **faithfulness** | Every statement of an answer is supported by its sources. That's not the same as true. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **false discovery rate** | The expected share of false alarms among the results you call discoveries. | [M01-26](../01-math/01-statistics/26-multiple-comparisons/) |
| **feature** | One input column of a model. | [M07-01](../03-machine-learning/07-ml-foundations/01-what-is-ml/) |
| **feature extraction (deep learning)** | Using a frozen pretrained network to describe the data, and training only a new head. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |
| **feature map** | The result of one kernel: how strongly its pattern is present at each place. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **feedback loop** | A model that learns from data it has influenced itself, so that its habits get stronger. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **few-shot prompting** | Putting a few solved examples in front of the question. No weight of the model changes. | [M16-01](../05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/) |
| **fine-tuning** | Training a pretrained network further on your own data, with small steps. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |
| **forward pass** | Computing the output of a network from its input, layer by layer. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **foundation model** | A large model that was trained once, at great cost, and is then used for many tasks. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |
| **freezing** | Excluding weights from the training, in PyTorch with requires_grad = False. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |

## G

| Term | Meaning | Lesson |
|---|---|---|
| **gate** | A small layer with a sigmoid whose output, between 0 and 1, decides how much passes. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |
| **Gaussian mixture model** | A description of data as a weighted sum of normal distributions, with soft memberships. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **GELU** | A smooth relative of ReLU, z times the normal distribution function; common in transformers. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **generative adversarial network (GAN)** | A generator and a discriminator that train against each other. | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/) |
| **generative model** | A model of the data itself, which can create new examples. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **generator** | The forger of a GAN: a network that turns random numbers into an example, and never sees a real one. | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/) |
| **GGUF** | A common file format for quantized language models, used by Ollama and llama.cpp. | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/) |
| **Gini impurity** | How mixed a group is: the chance that two random members belong to different classes. Zero for a pure group. | [M08-07](../03-machine-learning/08-supervised/07-decision-trees/) |
| **global average pooling** | Replacing each feature map by its average, before the last layer. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **GloVe** | Word vectors learned from how often words occur together (Stanford, 2014). | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **Grad-CAM** | A heat map made from the last feature maps, weighted by their influence (gradient) on one answer. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **gradient** | The list of all partial derivatives. It points straight uphill. | [M03-04](../01-math/03-calculus/04-partial-derivatives-gradients/) |
| **gradient boosting** | Adding small trees one after the other, each fitted to what the ones before still get wrong. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **gradient check** | Comparing computed slopes with the change of the loss after tiny nudges. | [M11-03](../04-deep-learning/11-nn-foundations/03-backpropagation-step-by-step/) |
| **gradient checkpointing** | Remembering only some vectors during a training and calculating the others again: less memory, more time. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **gradient clipping** | Shortening all slopes by the same factor if their norm is above a limit. | [M11-08](../04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/) |
| **gradient descent** | Finding a minimum by taking repeated steps downhill. | [M03-07](../01-math/03-calculus/07-gradient-descent/) |
| **gradient norm** | The size of all slopes together: the root of the sum of their squares. | [M11-08](../04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/) |
| **greedy decoding** | Always taking the most likely token. The same as temperature 0. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **ground truth** | The known right answers that the answers of a model are compared with. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **grounding** | Tying an answer to given sources, instead of the memory of the model. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **GRU** | Gated recurrent unit: a simpler relative of the LSTM with two gates and no separate cell. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |

## H

| Term | Meaning | Lesson |
|---|---|---|
| **hallucination** | A text from a language model that sounds right but is made up. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **HDBSCAN** | A form of DBSCAN that copes with groups of different density. | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| **He initialisation** | Random starting weights with the variance 2 / number of inputs, made for ReLU. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **Hessian** | The matrix of second derivatives: the curvature of a function. | [M03-09](../01-math/03-calculus/09-jacobian-hessian-taylor/) |
| **hidden layer** | A layer between the input and the output; it gives the data new coordinates. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **hidden state** | The numbers that a recurrent network carries from step to step: its memory. | [M13-01](../04-deep-learning/13-sequence-models/01-rnns/) |
| **hierarchical clustering** | Building a tree of clusters by merging the two closest groups again and again. | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| **hinge loss** | The loss of an SVM: zero for a point safely on the right side, and growing steadily once it enters the margin. | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| **HNSW** | An index with a network of neighbours in several layers. A search walks from coarse to fine. Short for hierarchical navigable small world. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |
| **hook** | A function that PyTorch calls whenever a layer has finished its calculation. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **horizon** | How far ahead a forecast looks. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **Huber loss** | Squared error for small errors, a straight line for large ones; robust against outliers. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **human oversight** | A person with the time, the knowledge and the right to overrule a model. | [M10-05](../03-machine-learning/10-applied-ml/05-ethics-case-studies/) |
| **hybrid search** | A search by words and a search by meaning, combined into one list. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **HyDE** | Searching with an answer that a model has invented, because it sounds more like the documents than the question does. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **hyperparameter** | A setting you choose before training, such as k in kNN. | [M07-08](../03-machine-learning/07-ml-foundations/08-hyperparameter-tuning/) |

## I

| Term | Meaning | Lesson |
|---|---|---|
| **ICE curve** | How the prediction for one row changes while one feature moves over its range. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **ImageNet** | A dataset of 1.2 million labelled photos in 1,000 classes; the classic test for image recognition. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **imbalanced data** | Data in which one class is much rarer than the others, such as fraud among payments. | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |
| **implicit feedback** | Behaviour such as views, clicks or purchases, as opposed to explicit ratings. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **imputation** | Filling in missing values with estimates. | [M04-04](../02-data-science/04-data-wrangling/04-handling-missing-values/) |
| **in-context learning** | A model picks up a task from examples in its prompt, without any change of its weights. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **independent events** | Events where knowing one tells you nothing about the other. | [M01-09](../01-math/01-statistics/09-probability-basics-sets-counting/) |
| **inductive bias** | What is built into a model before it sees any data, such as "neighbours belong together" in a CNN. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |
| **inertia** | In k-means, the sum of squared distances from all points to their cluster centres. | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **information gain** | The drop in entropy after a question: how many bits its answer tells you about the outcome. | [M08-07](../03-machine-learning/08-supervised/07-decision-trees/) |
| **inpainting** | Filling a hole in a picture with something invented that fits the surroundings. | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/) |
| **instance segmentation** | Finding a separate shape for each single object in a picture. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **instruction tuning** | The second training of a language model, on good examples of questions and answers. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **integral** | The area under a curve: a total built from infinitely many thin pieces. | [M03-05](../01-math/03-calculus/05-integrals-area/) |
| **intersection over union (IoU)** | The overlap of two boxes or areas: the shared area divided by the area covered by both. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **IQR** | Interquartile range: the width of the middle half of the data. | [M01-03](../01-math/01-statistics/03-spread-variance-std-iqr/) |
| **Isolation Forest** | Anomaly detection by random cuts: strange points are alone after few cuts. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **IVF (inverted file index)** | An index that sorts vectors into drawers with k-means and opens only the best drawers for a question. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |

## J

| Term | Meaning | Lesson |
|---|---|---|
| **Jacobian** | The matrix of first derivatives of a function with several outputs. | [M03-09](../01-math/03-calculus/09-jacobian-hessian-taylor/) |
| **joint distribution** | The probabilities of every combination of two or more variables. | [M01-12](../01-math/01-statistics/12-joint-marginal-conditional/) |
| **JSON** | A simple text format for data with named fields. Nearly every programming language can read it. | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/) |

## K

| Term | Meaning | Lesson |
|---|---|---|
| **k-anonymity** | Everybody in a table shares their identifying facts with at least k - 1 others. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **k-means** | Clustering by repeating two steps: join the nearest centre, move each centre to the mean of its points. | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **k-nearest neighbours (kNN)** | Predicts by copying the most similar training rows. | [M08-04](../03-machine-learning/08-supervised/04-k-nearest-neighbours/) |
| **kernel** | A function that gives the dot product of two points in a lifted space without lifting them; it acts as a measure of similarity. | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| **kernel (filter)** | The small table of weights that a convolution slides over a picture. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **KL divergence** | The extra surprise from using the wrong distribution. | [M01-19](../01-math/01-statistics/19-entropy-cross-entropy-kl/) |
| **knowledge cutoff** | The day when the training data of a model ends. It can't know what happened later. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **kurtosis** | How heavy the tails are: how prone the data is to extreme values. | [M01-05](../01-math/01-statistics/05-kurtosis/) |
| **KV cache** | Keeping the keys and values of the earlier tokens, so that only the new one must be calculated. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |

## L

| Term | Meaning | Lesson |
|---|---|---|
| **lag feature** | A past value of a series used as a column of the feature table; it must be at least as old as the horizon. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **language model** | A model that gives a chance to every token that could come next in a text. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **large language model (LLM)** | A network that gives every token in its vocabulary a chance to come next in a text. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **lasso** | Linear regression with a penalty that can set coefficients to exactly zero. | [M08-02](../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| **latent diffusion** | Diffusion on the short codes of an autoencoder instead of on the pixels; the idea behind Stable Diffusion. | [M14-04](../04-deep-learning/14-generative/04-diffusion-models/) |
| **latent space** | The hidden space of all codes: a map on which similar things lie close together. | [M14-01](../04-deep-learning/14-generative/01-autoencoders/) |
| **law of large numbers** | The average of more and more independent values settles on the true mean. | [M01-16](../01-math/01-statistics/16-lln-and-clt/) |
| **layer norm** | Bringing the numbers of each place to mean 0 and spread 1. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **learning rate** | The step size of gradient descent. | [M03-07](../01-math/03-calculus/07-gradient-descent/) |
| **learning-rate finder** | A short training run in which the learning rate grows after every step; the loss curve shows the useful range. | [M11-06](../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/) |
| **learning-rate schedule** | A plan that changes the learning rate during the training, usually from large to small. | [M11-06](../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/) |
| **least squares** | Choosing the line (or plane) with the smallest sum of squared errors. | [M02-06](../01-math/02-linear-algebra/06-linear-systems-least-squares/) |
| **lemmatization** | Looking up the basic form of a word in a dictionary: "feet" becomes "foot". | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/) |
| **lift** | How many times as often as usual B is bought when A is in the basket; mixed basket sizes push it above 1 by chance. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **likelihood** | How probable the observed data is under given parameter values. | [M01-21](../01-math/01-statistics/21-estimation-mle/) |
| **linearly separable** | Two classes that a straight line (or a flat surface) can separate without a mistake. | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |
| **linkage** | The rule for the distance between two groups: closest pair, farthest pair, average, or Ward. | [M09-02](../03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/) |
| **LLM-as-judge** | A language model that grades the answers of another model or application. Check it against verdicts that you trust first. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **Local Outlier Factor (LOF)** | Compares how crowded a point's place is with how crowded its neighbours' places are. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **log loss** | Cross-entropy used as a score for predicted probabilities. Lower is better. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **logistic regression** | A linear model whose output is squeezed into a probability. | [M08-03](../03-machine-learning/08-supervised/03-logistic-regression/) |
| **LoRA (low-rank adaptation)** | Fine-tuning that freezes the model and trains two thin tables A and B next to each large one. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **lost in the middle** | A language model uses the start and the end of a long text better than the middle. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **LSTM** | Long short-term memory: a recurrent network with a second memory (the cell) and three gates. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |

## M

| Term | Meaning | Lesson |
|---|---|---|
| **MAD** | Median absolute deviation: the median distance from the median; a measure of spread that outliers hardly change. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **MAE** | Mean absolute error: the average size of the errors. | [M07-05](../03-machine-learning/07-ml-foundations/05-regression-metrics/) |
| **margin** | The width of the empty street between two classes that an SVM makes as large as possible. | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| **marginal distribution** | The distribution of one variable alone, with the others summed out. | [M01-12](../01-math/01-statistics/12-joint-marginal-conditional/) |
| **market-basket analysis** | Finding out which products are bought together. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **Markov chain** | A process whose next state depends only on the current state. | [M01-18](../01-math/01-statistics/18-markov-chains/) |
| **mask (attention)** | A table of places that must get no attention, for example the empty ones. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **matrix** | A table of numbers, and also a way of moving points in space. | [M02-03](../01-math/02-linear-algebra/03-matrices-matrix-multiplication/) |
| **matrix factorization** | Describing each person and each item by a few numbers whose dot product predicts the rating. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **max pooling** | Keeping only the largest number of each block of a feature map. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **maximum likelihood** | Choosing the parameter values that make the observed data most probable. | [M01-21](../01-math/01-statistics/21-estimation-mle/) |
| **mean average precision (mAP)** | The grade of a detector: the area under the precision-recall curve, averaged over all kinds (and often over several IoU levels). | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **mean pooling** | Taking the average of all token vectors, to get one vector for the whole text. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **mean reciprocal rank (MRR)** | 1 divided by the place of the first relevant result, averaged over all questions. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **median** | The middle value of the sorted data. | [M01-02](../01-math/01-statistics/02-mean-median-mode/) |
| **merge conflict** | Two sides changed the same line, and Git asks a person to choose. | [M00-07](../00-foundations/00-python/07-git-github/) |
| **merging (an adapter)** | Adding the change of an adapter to the weights of the model for good. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **metadata filter** | A condition on facts about a text, such as its topic or date, that the database checks exactly during the search. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |
| **missing at random (MAR)** | Missingness that other observed columns can explain. | [M04-04](../02-data-science/04-data-wrangling/04-handling-missing-values/) |
| **mixture of experts** | Many feed-forward parts per block, and a switch that sends each word to only a few of them. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **MixUp** | Laying two pictures over each other and mixing their labels in the same proportion. | [M12-04](../04-deep-learning/12-cnn-vision/04-data-augmentation/) |
| **mode collapse** | A generator makes the same few things again and again: good quality, no variety. | [M14-03](../04-deep-learning/14-generative/03-generative-adversarial-networks/) |
| **model card** | One or two pages on what a model is for, how it was tested, by group, and what it must not be used for. | [M10-05](../03-machine-learning/10-applied-ml/05-ethics-case-studies/) |
| **monotonic constraint** | A rule that a prediction may only rise (or only fall) with a feature. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **Monte Carlo** | Answering a question by simulating it many times. | [M01-17](../01-math/01-statistics/17-monte-carlo-simulation/) |
| **multi-head attention** | Several attentions side by side, each with its own piece of the vectors. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **multicollinearity** | Features so strongly related that their separate effects can't be told apart. | [M08-01](../03-machine-learning/08-supervised/01-linear-regression/) |
| **multilayer perceptron (MLP)** | A network of fully connected layers with a non-linear function between them. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **multimodal** | Working with several kinds of data at once, such as pictures and text. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |

## N

| Term | Meaning | Lesson |
|---|---|---|
| **Naive Bayes** | A classifier that adds up the evidence of each feature as if the features were unrelated within each class. | [M08-05](../03-machine-learning/08-supervised/05-naive-bayes/) |
| **near miss (in RAG)** | A question whose subject is in the documents, but not its answer. Harder to refuse than a question about something else. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **negative sample** | A random word shown as a wrong neighbour while training word vectors. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **NF4** | A ruler for 4-bit weights with its 16 marks close together in the middle, where most weights are. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **NLP** | Natural language processing: computers that work with human language. | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/) |
| **non-maximum suppression (NMS)** | Keeping the best of many overlapping boxes and removing its duplicates. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **norm** | The length of a vector. | [M02-02](../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **normal distribution** | The symmetric bell curve, set by a mean and a standard deviation. | [M01-14](../01-math/01-statistics/14-continuous-distributions/) |
| **novelty detection** | Checking new cases against a clean sample of normal ones. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **null hypothesis (H₀)** | The "nothing is going on" claim that a test tries to reject. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |

## O

| Term | Meaning | Lesson |
|---|---|---|
| **object detection** | Finding the objects in a picture: a box and a kind for each of them. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **occlusion test** | Covering one part of the input after the other to see which one matters for the answer. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **OCR** | Optical character recognition: turning the picture of a text, such as a scanned page, into text. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **Ollama** | A free program that runs language models on your own computer and answers other programs. | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/) |
| **one-hot encoding** | One 0/1 column for each category. | [M06-01](../02-data-science/06-feature-engineering/01-encoding-categorical-variables/) |
| **one-hot vector** | Zeros with a single 1; every category gets its own axis. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **out-of-bag score** | A validation score for free: each row is judged only by the trees whose bootstrap sample missed it. | [M08-08](../03-machine-learning/08-supervised/08-bagging-random-forests/) |
| **outlier** | A value far from the rest. It may be an error, or the most interesting row. | [M04-05](../02-data-science/04-data-wrangling/05-detecting-handling-outliers/) |
| **overfitting** | Learning the noise in the training data, so new data is predicted badly. | [M07-04](../03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/) |
| **overlap (of chunks)** | The words that two neighbouring chunks share, so that sentences that belong together aren't torn apart. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **oversampling** | Repeating (or inventing) rare cases in the training data to balance the classes. | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |

## P

| Term | Meaning | Lesson |
|---|---|---|
| **p-value** | The probability of data at least this extreme if the null hypothesis were true. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |
| **padding** | A frame of zeros around a picture, so that the window can start at the border. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **padding (sequences)** | Filling up short sequences, so that all of them fit into one table. | [M13-01](../04-deep-learning/13-sequence-models/01-rnns/) |
| **partial dependence** | How the average prediction changes when one feature is varied and everything else stays the same. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **partial derivative** | The slope in one input while the others stay fixed. | [M03-04](../01-math/03-calculus/04-partial-derivatives-gradients/) |
| **patch** | A small square of a picture, usually 16 by 16 pixels: one "word" for a vision transformer. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |
| **patience** | In early stopping: the number of rounds without improvement that you accept before you stop. | [M11-07](../04-deep-learning/11-nn-foundations/07-regularization/) |
| **PCA** | Principal component analysis: new axes along the directions of greatest variance. | [M02-08](../01-math/02-linear-algebra/08-svd-and-pca/) |
| **percentile** | The value with a given percentage of the data at or below it. | [M01-06](../01-math/01-statistics/06-percentiles-box-plots-z-scores/) |
| **perceptron** | A neuron with a hard step that learns only from its mistakes (Rosenblatt, 1958). | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |
| **permutation importance** | How much worse a model gets when one column is shuffled. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **perplexity** | The effective number of choices: 2 to the power of the entropy. In t-SNE the neighbours of a point, in a language model the tokens it hesitates between. | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **pipeline** | Preparation steps and a model chained into one object, so nothing leaks. | [M07-09](../03-machine-learning/07-ml-foundations/09-pipelines-reproducibility/) |
| **pixel** | One point of a digital picture; it holds one number per channel. | [M12-01](../04-deep-learning/12-cnn-vision/01-images-tensors/) |
| **Poisson distribution** | The number of events in a fixed interval at a constant rate. | [M01-13](../01-math/01-statistics/13-discrete-distributions/) |
| **positional encoding** | A vector for each place that is added to the word vectors, because attention knows no order. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **power (of a test)** | The probability of detecting an effect that really exists. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |
| **precision** | Of the cases flagged positive, the share that really are. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **precision at k** | The share of real cases among the k with the highest scores. | [M09-05](../03-machine-learning/09-unsupervised/05-anomaly-detection/) |
| **precision@k** | The share of the first k suggestions that were hits. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **pretrained network** | A network whose weights were already trained, usually on a large public dataset. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |
| **prior and posterior** | What you believe before and after seeing the data. | [M01-29](../01-math/01-statistics/29-intro-bayesian-inference/) |
| **prompt** | The text that a language model gets before it answers. | [M16-01](../05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/) |
| **prompt caching** | The provider keeps a text it has already read, and reads it again for a small part of the price. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |
| **prompt chaining** | Splitting a job into small steps. The output of one step is the input of the next one, and code checks in between. | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/) |
| **prompt engineering** | Improving a prompt step by step, and measuring each step with a test. | [M16-01](../05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/) |
| **prompt injection** | An attack: a text from outside contains orders for the language model that reads it. | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/) |
| **proxy** | A column that stands in for another one, so that leaving out the second doesn't help. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **pruning** | Cutting back the branches of a decision tree that aren't worth their extra size. | [M08-07](../03-machine-learning/08-supervised/07-decision-trees/) |

## Q

| Term | Meaning | Lesson |
|---|---|---|
| **QLoRA** | LoRA on top of a frozen model whose weights are rounded to 4 bits. | [M18-02](../05-llms-ai/18-fine-tuning/02-lora-and-qlora/) |
| **quantization** | Storing the weights of a model with fewer bits, as whole numbers on a coarse ruler. | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/) |
| **quantization-aware training (QAT)** | Training in which the model already calculates with rounded weights, so that it gets used to them. | [M15-05](../05-llms-ai/15-nlp-llm/05-running-llms-locally/) |
| **query rewriting** | Turning a question into a better one before the search, for example a follow-up question into a complete one. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **query, key, value** | The three roles in attention: what do I need, what is found here, what do you get here. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |

## R

| Term | Meaning | Lesson |
|---|---|---|
| **RAG** | Retrieval-augmented generation: a search finds the right text, and the language model reads it before it answers. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **random forest** | Many decision trees, each grown on a bootstrap sample and with a random choice of features at every question, that vote. | [M08-08](../03-machine-learning/08-supervised/08-bagging-random-forests/) |
| **random variable** | A number decided by chance. | [M01-11](../01-math/01-statistics/11-random-variables-expectation-variance/) |
| **rank** | The number of independent directions in a matrix. | [M02-05](../01-math/02-linear-algebra/05-determinant-inverse-rank/) |
| **rate limit** | The largest number of requests or tokens that a customer may send per minute. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |
| **RBF kernel** | A similarity that is 1 for identical points and fades with distance; gamma sets how fast. | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| **recall** | Of the real positives, the share the model finds. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **recall of an index** | The share of the true nearest neighbours that an approximate search finds. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |
| **recall@k** | The share of all relevant items that appear among the first k suggestions. | [M10-02](../03-machine-learning/10-applied-ml/02-recommender-systems/) |
| **receptive field** | The part of the input that can influence one neuron. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **reciprocal rank fusion (RRF)** | A way to combine several rankings by place, not by score: each list gives 1 / (60 + place) points. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **recurrent neural network (RNN)** | A network that reads a sequence step by step and carries a memory from one step to the next. | [M13-01](../04-deep-learning/13-sequence-models/01-rnns/) |
| **regression test** | A check after every change: does everything that worked before still work? | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **regularization** | A penalty for large weights that reduces overfitting. | [M08-02](../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| **rehearsal** | Repeating old examples while learning new ones, against forgetting. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **ReLU** | The activation max(0, z): zero, then a straight ramp. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **reparameterization trick** | Writing a random number as middle + width times luck, so that slopes can flow through it. | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/) |
| **repetition penalty** | Tokens that already stand in the text get a lower score. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **repository** | A project folder whose whole history Git keeps. | [M00-07](../00-foundations/00-python/07-git-github/) |
| **reranker (cross-encoder)** | A model that reads a question and a passage together and scores how well they fit. Precise but slow, so it only sorts the candidates of a faster search. | [M16-06](../05-llms-ai/16-prompt-rag/06-advanced-rag/) |
| **residual** | Actual value minus predicted value. | [M07-05](../03-machine-learning/07-ml-foundations/05-regression-metrics/) |
| **residual block** | A block that adds its input to its result: out = f(x) + x. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **responsibility** | The probability that a point came from a given component of a mixture. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **retrieval** | The search step of RAG: finding the chunks that fit the question. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **reweighing** | Training weights that remove the connection between a group and the label. | [M10-04](../03-machine-learning/10-applied-ml/04-bias-fairness-privacy/) |
| **ridge** | Linear regression with a penalty that shrinks every coefficient. | [M08-02](../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/) |
| **RMSE** | Root mean squared error: like MAE, but big errors count for more. | [M07-05](../03-machine-learning/07-ml-foundations/05-regression-metrics/) |
| **ROC AUC** | The probability that a random positive is scored above a random negative. | [M07-06](../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **RoPE** | Rotary position embedding: queries and keys are rotated by an angle that depends on their place. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **R²** | How much better a model is than always predicting the mean. 1 is perfect; it can be negative. | [M07-05](../03-machine-learning/07-ml-foundations/05-regression-metrics/) |

## S

| Term | Meaning | Lesson |
|---|---|---|
| **saliency map** | A picture that shows how much each place counts for the answer of a model. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **sampling (of tokens)** | Drawing the next token by lot, with the chances that the model gives. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **sampling bias** | Error from a sample that doesn't represent the population. More data doesn't fix it. | [M01-20](../01-math/01-statistics/20-sampling-sampling-distributions/) |
| **SARIMA** | A forecasting model built from past values, differences and past surprises, also for the season. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **saturation** | A neuron far out on the flat part of its activation; hardly any blame gets through. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **scaling law** | A formula that predicts the loss of a language model from its number of weights and the amount of text it reads. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **scaling laws** | The observation that the loss of language models falls steadily with more weights, text and computing time. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **search mistake and reading mistake** | Two ways in which RAG fails: the answer isn't in the chunks; or it is, and the model still answers wrongly. | [M16-05](../05-llms-ai/16-prompt-rag/05-rag-pipeline/) |
| **seasonal naive** | The forecast "same as one season ago": the baseline to beat. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **self-attention** | Attention in which queries, keys and values all come from the same text. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **self-consistency** | Asking the same question several times and taking the most frequent answer. If the answers differ a lot, be careful. | [M15-07](../05-llms-ai/15-nlp-llm/07-llm-limitations/) |
| **self-supervised learning** | Learning without labels: the task is made from the data itself, for example guessing a hidden part. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |
| **semantic search** | Searching by meaning: the documents whose embeddings are nearest to the embedding of the question. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **semantic segmentation** | Giving each pixel of a picture a kind, such as road or person, without counting objects. | [M12-06](../04-deep-learning/12-cnn-vision/06-object-detection-segmentation/) |
| **sentence embedding** | A vector for a whole text, also called text embedding. Texts with a similar meaning get similar directions. | [M16-03](../05-llms-ai/16-prompt-rag/03-embeddings-semantic-search/) |
| **sentiment analysis** | Deciding whether a text is positive or negative. | [M13-02](../04-deep-learning/13-sequence-models/02-lstm-gru/) |
| **seq2seq** | A network that turns one sequence into another, with an encoder that reads and a decoder that writes. | [M13-04](../04-deep-learning/13-sequence-models/04-attention/) |
| **SHAP value** | A feature's fair share of the difference between one prediction and the average prediction. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **shortcut (skip connection)** | The way of the input around some layers; it's added at the end. | [M12-03](../04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/) |
| **shortcut learning** | A model uses a hint that only exists in the collected data instead of the real reason. | [M12-07](../04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/) |
| **sigmoid** | The S-shaped function that turns any number into a value between 0 and 1. | [M08-03](../03-machine-learning/08-supervised/03-logistic-regression/) |
| **sign test** | Treats every changed case as a coin toss, fixed or broken, and asks how often luck gives a result this one-sided. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **silhouette** | A score from -1 to 1 for how much closer a point is to its own cluster than to the next one. | [M09-01](../03-machine-learning/09-unsupervised/01-k-means-clustering/) |
| **Simpson's paradox** | A trend that disappears or reverses when the data is split into groups. | [M01-08](../01-math/01-statistics/08-correlation-vs-causation/) |
| **singular value decomposition (SVD)** | Writing any matrix as a rotation, a stretch and another rotation. | [M02-08](../01-math/02-linear-algebra/08-svd-and-pca/) |
| **skewness** | How lopsided a distribution is. Positive means a long right tail. | [M01-04](../01-math/01-statistics/04-skewness/) |
| **skip-gram** | Learning word vectors by telling real neighbours of a word from random words. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **slerp** | Walking between two codes in an arc instead of a straight line. | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/) |
| **smoothing** | Adding a small imaginary count to everything, so that an unseen event is rare rather than impossible. | [M08-05](../03-machine-learning/08-supervised/05-naive-bayes/) |
| **SMOTE** | Inventing new rare cases on the lines between a rare case and its nearest rare neighbours. | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |
| **soft clustering** | Clustering that gives each point a probability for every group instead of one label. | [M09-03](../03-machine-learning/09-unsupervised/03-gaussian-mixture-models/) |
| **softmax** | Turns a list of scores into probabilities that add up to 1. | [M08-03](../03-machine-learning/08-supervised/03-logistic-regression/) |
| **special token** | A signal for a language model instead of a piece of text: end of a text, padding, a new message. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |
| **stacking** | Training a small model on the out-of-fold predictions of several others to combine them. | [M08-09](../03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **staging area** | Git's waiting room: the changes chosen for the next commit. | [M00-07](../00-foundations/00-python/07-git-github/) |
| **standard deviation** | The typical distance of values from their mean. | [M01-03](../01-math/01-statistics/03-spread-variance-std-iqr/) |
| **standard error** | The standard deviation of an estimate across repeated samples. | [M01-20](../01-math/01-statistics/20-sampling-sampling-distributions/) |
| **standardization** | Subtracting the mean and dividing by the standard deviation. | [M04-07](../02-data-science/04-data-wrangling/07-scaling-normalization-transforms/) |
| **state_dict** | A dictionary with all weights of a PyTorch network, used for saving and loading. | [M11-05](../04-deep-learning/11-nn-foundations/05-pytorch-basics/) |
| **stationary** | Said of a series whose mean, spread and memory don't change over time. | [M10-01](../03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/) |
| **stemming** | Cutting off the endings of words by simple rules, so that "bored" and "boring" become the same; the result may be no real word. | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/) |
| **stochastic gradient descent (SGD)** | Gradient descent that uses a small random batch for each step. | [M03-08](../01-math/03-calculus/08-sgd-momentum-adam/) |
| **stratified split** | A split that keeps the class shares the same in every part. | [M07-03](../03-machine-learning/07-ml-foundations/03-train-validation-test-splits/) |
| **streaming (of an answer)** | Sending each piece of an answer as soon as it is written. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |
| **stride** | How many pixels the window of a convolution moves in each step. | [M12-02](../04-deep-learning/12-cnn-vision/02-convolutions/) |
| **structured output** | An answer of a language model in a fixed form, for example JSON, that a program can read and check. | [M16-02](../05-llms-ai/16-prompt-rag/02-advanced-prompting-techniques/) |
| **subword** | A piece of a word, such as "un" or "able", used as a token, so that no word is unknown. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |
| **summary token** | An extra vector that collects from all others and gives the answer; also called class token. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |
| **supervised learning** | Learning from examples that come with the right answer. | [M07-01](../03-machine-learning/07-ml-foundations/01-what-is-ml/) |
| **support (of a set)** | The share of baskets that contain all products of the set. | [M09-06](../03-machine-learning/09-unsupervised/06-association-rules-market-basket/) |
| **support vector** | A training point that touches the margin or stands in it. Only these points decide where an SVM's boundary runs. | [M08-06](../03-machine-learning/08-supervised/06-support-vector-machines/) |
| **surrogate model** | A simple model that imitates the predictions of a complex one, to explain it. | [M10-03](../03-machine-learning/10-applied-ml/03-model-interpretability/) |
| **symmetry problem** | Neurons that start with equal weights stay equal; random starting weights prevent it. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **system prompt** | Rules from the developer that stand above the conversation with a language model. | [M15-06](../05-llms-ai/15-nlp-llm/06-using-hosted-llm-apis/) |

## T

| Term | Meaning | Lesson |
|---|---|---|
| **t-SNE** | A method that draws a flat map in which neighbours stay neighbours; sizes and distances of groups mean little. | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **t-test** | A test for a difference between means when the spread is estimated from the data. | [M01-24](../01-math/01-statistics/24-t-tests-chi-square-anova/) |
| **target encoding** | Replacing a category with the average target of its rows. | [M06-01](../02-data-science/06-feature-engineering/01-encoding-categorical-variables/) |
| **temperature** | A number that divides the scores before a token is drawn: below 1 careful, above 1 daring. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **tensor** | An array of numbers in PyTorch that can live on a GPU and remember how it was made. | [M11-05](../04-deep-learning/11-nn-foundations/05-pytorch-basics/) |
| **TensorBoard** | A tool that stores and draws the numbers logged during trainings. | [M11-08](../04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/) |
| **test set (for LLM applications)** | Fixed questions with accepted answers, also some without an answer, that you run after every change. | [M16-07](../05-llms-ai/16-prompt-rag/07-evaluating-llm-applications/) |
| **test-time augmentation** | Averaging a model's answers for several versions of the same picture. | [M12-04](../04-deep-learning/12-cnn-vision/04-data-augmentation/) |
| **test-time compute** | Computing time that a model spends on thinking steps while it answers. | [M15-03](../05-llms-ai/15-nlp-llm/03-how-llms-work/) |
| **TF-IDF** | Word counts weighted so that words found in few documents count for more. | [M06-03](../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/) |
| **tidy data** | One variable per column, one observation per row. | [M04-08](../02-data-science/04-data-wrangling/08-tidy-data-reshaping/) |
| **token** | The piece of text that a model reads: a letter, a piece of a word, or a word. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **tokenizer** | The program that cuts a text into tokens and gives each one its number; every language model has its own. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |
| **top-k** | Only the k most likely tokens may take part in the draw. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **top-k sampling** | Drawing the next token only from the k most likely ones. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **top-p (nucleus sampling)** | Only the smallest group of top tokens that together reach the chance p may take part in the draw. | [M15-04](../05-llms-ai/15-nlp-llm/04-temperature-top-k-top-p/) |
| **top-p sampling** | Drawing the next token only from the best ones that together have the chance p. | [M13-06](../04-deep-learning/13-sequence-models/06-tiny-transformer-pytorch/) |
| **train mode and eval mode** | The two states of a PyTorch network; dropout and batch norm behave differently in them. | [M11-07](../04-deep-learning/11-nn-foundations/07-regularization/) |
| **transfer learning** | Using a model trained on one task as the starting point for another one. | [M12-05](../04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/) |
| **transformer** | A network of blocks with self-attention and feed-forward parts; the base of modern language models. | [M13-05](../04-deep-learning/13-sequence-models/05-transformer-architecture/) |
| **trustworthiness** | A score from 0 to 1: are neighbours on a map real neighbours in the original data? | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **type I and type II errors** | A false alarm, and a missed real effect. | [M01-23](../01-math/01-statistics/23-hypothesis-testing-fundamentals/) |

## U

| Term | Meaning | Lesson |
|---|---|---|
| **UMAP** | A fast method for maps that keep neighbourhoods; it can also place new points. | [M09-04](../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **underfitting** | A model too simple to capture the pattern, even in its training data. | [M07-04](../03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/) |
| **undersampling** | Dropping most cases of the common class from the training data. | [M08-10](../03-machine-learning/08-supervised/10-handling-imbalanced-data/) |
| **universal approximation theorem** | A network with one hidden layer can come as close as you like to any continuous function on a limited range, if it has enough neurons. | [M11-02](../04-deep-learning/11-nn-foundations/02-multilayer-perceptron-scratch/) |
| **unsupervised learning** | Finding structure in data that has no labels. | [M07-01](../03-machine-learning/07-ml-foundations/01-what-is-ml/) |
| **UTF-8** | The code that stores each character as one to four bytes. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |

## V

| Term | Meaning | Lesson |
|---|---|---|
| **validation set** | Examples kept out of the training and used to compare settings. | [M11-06](../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/) |
| **vanishing gradient** | The blame shrinks from layer to layer on the way back, so the first layers hardly learn. | [M11-04](../04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/) |
| **variance** | The average squared distance from the mean. | [M01-03](../01-math/01-statistics/03-spread-variance-std-iqr/) |
| **variational autoencoder (VAE)** | An autoencoder that gives every picture a small cloud instead of a point, so that random codes can be decoded, too. | [M14-02](../04-deep-learning/14-generative/02-variational-autoencoders/) |
| **vector** | An ordered list of numbers, which is also an arrow in space. | [M02-01](../01-math/02-linear-algebra/01-vectors/) |
| **vector database** | A database that stores vectors with ids, texts and metadata. It searches by similarity, filters, and can change and save its entries. | [M16-04](../05-llms-ai/16-prompt-rag/04-vector-databases/) |
| **vision transformer (ViT)** | A transformer that reads the patches of a picture like the words of a sentence. | [M13-07](../04-deep-learning/13-sequence-models/07-vision-transformers/) |

## W

| Term | Meaning | Lesson |
|---|---|---|
| **warm-up** | A short phase at the start of a training in which the learning rate rises. | [M11-06](../04-deep-learning/11-nn-foundations/06-training-loop-optimizers/) |
| **weight decay** | Shrinking all weights by a tiny percentage in each training step. | [M11-07](../04-deep-learning/11-nn-foundations/07-regularization/) |
| **window function** | SQL that ranks, accumulates or looks back over rows without collapsing them. | [M04-03](../02-data-science/04-data-wrangling/03-sql-data-science/) |
| **word embedding** | A learned vector for each word; words used in similar ways get similar vectors. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **word2vec** | The program (Google, 2013) that made skip-gram word vectors famous. | [M13-03](../04-deep-learning/13-sequence-models/03-word-embeddings/) |
| **WordPiece** | The tokenizer method of BERT: pieces inside a word start with ##, and a new word is cut by taking the longest piece first. | [M15-02](../05-llms-ai/15-nlp-llm/02-subword-tokenizers-bpe-wordpiece/) |

## X

| Term | Meaning | Lesson |
|---|---|---|
| **XOR** | "One or the other, but not both": the simplest rule that a single neuron can't learn. | [M11-01](../04-deep-learning/11-nn-foundations/01-neuron-perceptron/) |

## Z

| Term | Meaning | Lesson |
|---|---|---|
| **z-score** | How many standard deviations a value is from the mean. | [M01-06](../01-math/01-statistics/06-percentiles-box-plots-z-scores/) |
| **zero-shot prompting** | Asking a model without any solved example. | [M16-01](../05-llms-ai/16-prompt-rag/01-prompt-engineering-basics/) |
| **Zipf's law** | In most texts, the word in place 100 of the ranking is about 10 times rarer than the one in place 10. | [M15-01](../05-llms-ai/15-nlp-llm/01-classic-nlp-pipeline/) |
