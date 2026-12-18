# Datasets

Datasets used in AI Odyssey. Each notebook loads its own data, from a library or a public URL. Nothing is stored in this repository.

Datasets keep their **original licences**, which are not covered by this repository's MIT or CC BY 4.0 licences. Check each dataset's licence on its source page before reusing it, and record it in the table below when a lesson starts using it.

| Dataset | How it loads | Used in | Licence |
|---|---|---|---|
| Gapminder (life expectancy, population, GDP per person, 1952–2007) | `plotly.express.data.gapminder()` (bundled, offline) | M01-01, M01-02, M01-03, M01-04, M01-08, M01-15, M01-24 (paired t-test 2002 vs 2007, Welch's ANOVA by continent, QQ plots) | to verify (Gapminder Foundation). Known error: North Korea carries South Korea's codes (KOR / 410) |
| Tips, Iris | `plotly.express.data` (bundled, offline) | M01-01, M01-02, M01-03, M01-04, M01-05, M01-11, M01-12, M01-21 (normal and log-normal MLE, 3D likelihood, classifier by hand), M01-22 (intervals for the mean tip, proportions, differences), M01-23 (smokers vs non-smokers, dinner vs lunch: permutation and t-tests), M01-24 (QQ plot of tips), M01-25 (skewed bills by day: Mann-Whitney, Kruskal-Wallis, outliers, AUC), M01-26 (72 subgroup tests: forking paths) | to verify |
| UC Berkeley graduate admissions 1973 (six largest departments) | typed into the notebook (24 published numbers) | M01-08 | published data (Bickel, Hammel and O'Connell, 1975; also R's `UCBAdmissions`) |
| Kidney-stone treatments | typed into the notebook (8 published numbers) | M01-08 | published data (Charig and others, 1986, BMJ) |
| Sleep data (extra hours of sleep for 10 patients with two drugs) | typed into the notebook (20 published numbers; also R's `sleep`) | M01-25 (Wilcoxon signed-rank, sign test, paired t-test) | published data (Cushny and Peebles, 1905; analysed by "Student", 1908) |
| Simulated A/B test (an online bookshop's checkout test: 33,634 visitors over 14 days, device, group, purchase, revenue) | generated in the notebook (`load_experiment`, seeded; no download) | M01-28 (lesson, playground, exercises incl. a second test with a planted sample ratio mismatch), M01-29 (playground section 7; the lesson and exercise 3 reuse its counts) | not applicable (simulated) |
| Palmer Penguins | `seaborn.load_dataset("penguins")`, fallback: the palmerpenguins CSV on GitHub, then a simulated copy | M01-01, M01-03, M01-06, M01-07, M01-08, M01-12 challenge, M01-14 (lesson, playground, exercises 2 and 4, challenge), M01-19, M01-21 (mixture challenge), M01-24 (one-sample and two-sample t-tests, ANOVA, Tukey, assumptions), M02-01 (each penguin as a 4D vector: lesson, playground, exercises), M02-02 (distances and nearest neighbours) | CC0 (palmerpenguins; Gorman, Williams and Fraser, 2014) |
| UCI Student Performance (Portuguese secondary schools: math and Portuguese grades 0–20, absences, failures) | zip from the UCI repository via `urllib`, fallback: a simulated copy | M01-06, M01-07 challenge, M01-08 | CC BY 4.0 (Cortez and Silva, 2008) |
| Titanic passengers (survived, class, sex; 891 rows) | `seaborn.load_dataset("titanic")`, fallback: rebuilt from the published counts by class and sex | M01-09, M01-10, M01-12, M01-24 (chi-square tests of class, sex and survival) | to verify (seaborn-data; originally the Kaggle/Encyclopedia Titanica passenger list) |
| NY Lottery Powerball winning numbers (draws from 7 October 2015 to 31 December 2025) | CSV from the data.ny.gov API (`d6yy-54nr`) via `urllib`, fallback: simulated fair draws | M01-09 challenge | to verify (New York State open-data terms of use) |
| SMS Spam Collection (5,574 text messages labelled spam or ham) | zip from the UCI repository via `urllib`, fallback: simulated messages from a small vocabulary | M01-10 (lesson, playground, challenge) | CC BY 4.0 (UCI; Almeida, Gómez Hidalgo and Yamakami, 2011) |
| Online Shoppers Purchasing Intention (12,330 visits to an online shop; month, visitor type, purchase yes/no) | zip from the UCI repository via `urllib`, fallback: simulated visits with the real monthly purchase rates | M01-13 (lesson, exercise 2), M01-15 (lesson, playground, exercise 2), M01-29 (lesson, playground, exercises 1-2) | CC BY 4.0 (UCI; Sakar, Polat, Katircioglu and Kastro, 2019) |
| USGS earthquake catalogue (every earthquake of magnitude 6+ worldwide, 2000-2024; 3,729 rows) | CSV from the USGS FDSN event API via `pandas.read_csv`, fallback: simulated main shocks plus aftershocks | M01-13 (lesson, playground, exercise 3, challenge), M01-14 (lesson, playground, exercise 3), M01-15 (lesson, playground, exercises 3 and 4), M01-21 (exercise 2) | public domain (U.S. Geological Survey) |
| Prussian horse-kick deaths (200 corps-years) | typed into the notebook (5 published counts) | M01-13 | published data (von Bortkiewicz, 1898) |
| Tiny Shakespeare (about 40,000 lines of Shakespeare's plays, 1.1 MB) | text file from Andrej Karpathy's `char-rnn` GitHub repository via `urllib`, fallback: simulated text with Zipf's-law word frequencies | M01-15 (lesson, playground, exercises 1 and 4); M01-18 (lesson, playground, exercise 3, challenge; offline fallback: three sonnets typed in); M01-19 (letter frequencies, Huffman challenge) | the plays are in the public domain; the repository is MIT-licensed |
| Ames Housing (every house sold in Ames, Iowa, 2006-2010; 2,930 sales: price, lot area, living area, year built) | `sklearn.datasets.fetch_openml(name="ames_housing", version=1)` (OpenML 43926, about 1 MB, cached), fallback: simulated log-normal prices and areas with a few huge lots | M01-16 (lesson, playground, exercises, challenge), M01-27 (neighbourhood samples for bootstrap and permutation tests; the whole city as a population for coverage checks; a paired model comparison; the offline fallback simulates each neighbourhood from its real size and typical prices) | listed as public on OpenML (compiled by De Cock, 2011, Journal of Statistics Education, from the Ames City Assessor's Office) |
| US births by day (2000-2014, 57 million births; share of births on each day of the year) | CSV from FiveThirtyEight's `data` GitHub repository via `pandas.read_csv`, fallback: simulated odds with a late-summer peak and holiday dips | M01-17 (lesson, playground) | CC BY 4.0 (FiveThirtyEight; source: Social Security Administration) |
| S&P 500 total return index, monthly (1990-2025) | `yfinance` (`^SP500TR`), fallback FRED `SP500` (price index), then simulated returns | M01-17 (lesson, playground, exercise 4) | to verify (Yahoo terms; FRED/S&P) |
| Seattle daily weather (2012-2015, 1,461 days: precipitation, temperatures, wind) | CSV from the `vega-datasets` GitHub repository via `pandas.read_csv`, fallback: a simulated seasonal wet/dry chain | M01-18 (lesson, playground, exercises 2 and 3); M01-19 (forecast scoring, exercise 2) | vega-datasets is BSD-3-licensed; the underlying NOAA records are public domain |
| UCI Adult (1994 US Census extract, 32,561 adults: age, sex, relationship, education, hours worked, capital gains, income over 50K) | `adult.data` from the UCI Machine Learning Repository via `pandas.read_csv`, fallback: a simulated population with similar columns and relationships | M01-20 (the population for the lesson, playground, exercises and challenge), M01-21 (exercise 4), M01-22 (the population for coverage checks), M01-23 (Type I error, power and peeking simulations: hours, capital gains, income by sex), M01-25 (exercise 4: rank tests on capital gains), M01-26 (hours by 31 countries of birth and 15 occupations: Bonferroni and BH corrections) | CC BY 4.0 (B. Becker and R. Kohavi, 1996, UCI) |
| Wikipedia daily page views, 2024 ("Ladislaus Bortkiewicz", "Method of moments (statistics)", "Maximum likelihood estimation") | Wikimedia REST pageviews API via `urllib` (generic User-Agent), fallback: simulated counts with a weekly rhythm and extra variation | M01-21 (lesson, playground, exercise 3) | CC0 (Wikimedia Foundation pageview data) |
| Wind (direction, strength, frequency) | `plotly.express.data.wind()` (bundled, offline) | M01-01 challenge | to verify |
| California Housing | `sklearn.datasets.fetch_california_housing` (downloads once), M01-07 fallback: a simulated copy | M01-04 challenge, M01-07 | to verify (StatLib; Pace and Barry, 1997) |
| Anscombe's quartet | `seaborn.load_dataset("anscombe")`, fallback: the 44 values typed into the notebook | M01-07 | published data (Anscombe, 1973) |
| Tips, Iris, Anscombe | `seaborn.load_dataset` | M00, M01, M05, M09 | to verify |
| Titanic | `seaborn.load_dataset` | M04, M07, M08 | to verify |
| Wine (178 wines, 13 chemical measurements, 3 cultivars) | `sklearn.datasets.load_wine` (bundled with scikit-learn, no download) | M02-01 challenge (wines as 13D vectors) | CC BY 4.0 (UCI Machine Learning Repository; Aeberhard and Forina) |
| Handwritten digits (1,797 images of 8 x 8 pixels) | `sklearn.datasets.load_digits` (bundled with scikit-learn, no download) | M02-02 (cosine similarity of average images; challenge: nearest-centroid and nearest-neighbour classification) | CC BY 4.0 (UCI Machine Learning Repository; Alpaydin and Kaynak) |
| Movie ratings (6 people x 6 movies) | made up in the notebook, labelled as such (MovieLens was considered, but its HTTPS certificate chain fails verification in Python) | M02-02 (lesson, playground, exercise 2) | not applicable (made up) |
| California Housing, Breast cancer | `sklearn.datasets` | M01, M06, M07, M08 | to verify |
| Ames Housing | `sklearn.datasets.fetch_openml` | M05, M06, M08 | to verify |
| S&P 500 daily prices (1990–2025) | `yfinance` (Yahoo Finance), fallback FRED `SP500` CSV, then Plotly's bundled `stocks` | M01-05 | to verify (Yahoo terms; FRED/S&P) |
| AAPL, GLD, BTC-USD daily prices | `yfinance` | M01-05 challenge | to verify |
| Stock returns | `yfinance` (with fallback sample) | M10 | to verify |
| Adult Census | `fetch_openml` / UCI | M08, M10 | CC BY 4.0 (B. Becker and R. Kohavi, UCI); used in M01-20 (row above) |
| SMS Spam Collection | UCI | M06, M08 | to verify |
| Online Retail | UCI | M09 | to verify |
| Bike Sharing | UCI | M06, M10, M20 | to verify |
| MovieLens 100k | GroupLens | M10 | to verify |
| COMPAS | ProPublica | M10 | to verify |
| MNIST, Fashion-MNIST, CIFAR-10 | `torchvision.datasets` | M11–M14 | to verify |
| IMDB reviews | Hugging Face `datasets` | M13, M15 | to verify |
| Tiny Shakespeare | public URL | M13 | to verify |
| GloVe vectors | public URL / `gensim` | M13 | to verify |
| Gymnasium environments | `gymnasium` | M17 | to verify |
