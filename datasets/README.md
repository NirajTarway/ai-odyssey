# Small data files

Files that are stored here because the original is large or changes every day. The notebooks load them on their own.

| File | Content | Source and licence |
|---|---|---|
| [towns.csv](towns.csv) | 5,600 names of towns in eight countries (700 each) with latitude and longitude | [GeoNames](https://www.geonames.org/), file `cities5000`, downloaded on 27 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the 700 largest places of each country whose names have 3 to 18 letters and occur in only one of the eight countries; plain small letters; rounded coordinates |
| [word_vectors.npz](word_vectors.npz) | 28,000 English words with 100 numbers each (NumPy file: `words`, `vectors`) | [GloVe](https://nlp.stanford.edu/projects/glove/) by Jeffrey Pennington, Richard Socher and Christopher Manning (2014), trained on Wikipedia 2014 and Gigaword 5, from [gensim-data](https://github.com/piskvorky/gensim-data) `glove-wiki-gigaword-100`, [public domain (PDDL)](https://opendatacommons.org/licenses/pddl/1-0/). Changes: the 20,000 most frequent words, plus the words of the film reviews in M13; rounded to 16 bits |
| [clothes_forger.npz](clothes_forger.npz) | The weights of a small network that invents pictures of clothes (700,000 numbers), and its drawings at six moments of the training (`stages`, `steps`) | Made for this course: a GAN trained for 24,000 rounds on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando, [MIT licence](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)). Used in M14-03 |
