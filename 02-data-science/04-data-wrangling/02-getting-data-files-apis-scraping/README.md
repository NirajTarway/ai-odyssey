# Getting data: files, APIs, web scraping

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 2 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/02-getting-data-files-apis-scraping/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/02-getting-data-files-apis-scraping/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/02-getting-data-files-apis-scraping/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/02-getting-data-files-apis-scraping/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read awkward CSV files correctly (`sep`, `decimal`, `skiprows`, `na_values`, `parse_dates`)<br>• read and write Excel (several sheets), JSON (nested, with `json_normalize`) and Parquet<br>• call a REST API with `requests`: parameters, timeouts, status codes, errors<br>• scrape a table from a web page with BeautifulSoup, responsibly<br>• clean scraped data and choose a format to save it |
| **Before you start** | [M04-01 The data science lifecycle](../01-data-science-lifecycle-roles/) and [M00-05 pandas](../../../00-foundations/00-python/05-pandas-essentials/) |
| **Time** | about 90 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab; internet for the API and scraping sections |
| **Data** | real daily weather for London (and other cities) in 2024 from the free [Open-Meteo](https://open-meteo.com/) archive API (CC BY 4.0), and the table of countries by population from [Wikipedia](https://en.wikipedia.org/wiki/List_of_countries_by_population_(United_Nations)) (CC BY-SA 4.0; figures from the UN *World Population Prospects*). Small example files (a station export, a bike-station JSON, a shop workbook) are created by the notebooks. Without internet, the notebooks use simulated weather and a saved snapshot of a few table rows, and say so. |

## The picture

![Bar chart of London's rain by month in 2024, coloured by the average daily high. September is the wettest month, with about 170 mm.](images/weather-from-an-api.png)

*A year of weather, straight from a free web API: no file to download, no account.*

## Why it matters

Every analysis starts with getting data into a table, and real data arrives in many shapes: an export with semicolons and decimal commas, a workbook with a sheet per month, JSON from a web service, Parquet from a warehouse, or a table on a web page. The right reader with the right options turns hours of copy-pasting into one line, and checking what you read stops silent errors (a `-999` read as a temperature) before they reach your results.

## Intuition

Think of data sources as doors into a building, in order of preference:

1. **The front door: an official download or an API.** Made for programs, documented, stable.
2. **The side door: files someone sends you.** Usually fine, but read them carefully: every system exports a little differently.
3. **The window: scraping a web page.** Possible, but the page was built for people, it changes without warning, and the owner sets the rules (`robots.txt`, terms of use). Knock politely: identify yourself, go slowly, and save what you take so you don't come back.

## Key code

| Task | Code |
|---|---|
| a European-style CSV | `pd.read_csv(f, skiprows=1, sep=";", decimal=",", na_values=["n/a", -999], parse_dates=["date"], date_format="%d.%m.%Y")` |
| every sheet of a workbook | `pd.read_excel(f, sheet_name=None)` (a dict of DataFrames) |
| nested JSON to a table | `pd.json_normalize(records)`; lists inside: `record_path="items", meta=[...]` |
| typed, compact storage | `df.to_parquet(f)`, `pd.read_parquet(f)` |
| an API call | `r = requests.get(url, params={...}, timeout=30)`, `r.raise_for_status()`, `r.json()` |
| a table from HTML | `BeautifulSoup(html, "lxml").find("table", class_="wikitable")`, then `get_text(" ", strip=True)` per cell; or `pd.read_html` |
| the site's rules | `urllib.robotparser`: `can_fetch(user_agent, url)` |

## Results from the lesson

| Question | Answer |
|---|---|
| reading the station export with the defaults | an **error**; with only `sep` and `skiprows`, no error but **every column is text** |
| a `-999` left in the data | the average daily high for the week becomes **−117 °C** instead of **8.6 °C** |
| CSV vs Parquet, 1 million rows | Parquet is **about a quarter of the size**, keeps dates and categories, and in Colab reads **10 to 30 times faster** |
| London 2024 (Open-Meteo) | 366 days; warmest **31.2 °C on 12 August**, coldest **−5.2 °C on 18 January**; **894 mm** of rain on 148 days; September wettest (169 mm), June driest (25 mm) |
| a request with a wrong variable name | **status 400**, with the reason in the JSON answer |
| the scraped population table | **237** countries and territories; Africa grew **2.3%** in a year, Europe shrank **0.2%**; India had passed China |

## The playground

| Section | What you do |
|---|---|
| Read it right | switch `read_csv` options on and off and watch the awkward file become a clean table |
| API explorer | pick a city, a year and a variable; see the request URL and the data (with a download cache) |
| A year of weather | London 2024 with variable buttons and a range slider (works without a kernel) |
| Same table, four formats | file sizes and reading times of CSV, JSON, Excel and Parquet (works without a kernel) |
| Drill into the scraped table | a clickable treemap of region → subregion → country (works without a kernel) |

<details>
<summary><b>Deep dive: scraping responsibly, and the law</b></summary>

Being able to download a page doesn't mean you may do anything with it. Three separate questions:

- **May a program fetch it?** `robots.txt` states the site's wishes for automated access. It isn't a lock, but ignoring it is bad practice and can get you blocked. Some sites forbid scraping in their terms of use even where `robots.txt` doesn't.
- **May you use the content?** Text and data can be protected by copyright or database rights. Wikipedia's text is CC BY-SA, so you may reuse it with attribution under the same licence; many sites allow much less.
- **Is there personal data?** Names, photos and profiles are personal data under laws like the EU's GDPR, wherever they were published. Collecting them needs a lawful reason, even for research.

Practical rules: prefer an API or a download; identify yourself with a `User-Agent`; one request at a time with pauses; cache pages so you never fetch the same one twice; take only what you need; and cite your sources. Laws differ between countries; for anything beyond learning or personal research, check the site's terms and get advice.

</details>

## Summary

- `read_csv` has an option for each quirk: `sep`, `decimal`, `thousands`, `skiprows`, `comment`, `na_values`, `parse_dates`, `encoding`. Check `shape`, `head()` and `dtypes` after every read: wrong reads often raise no error.
- Excel: `sheet_name=None` for all sheets; JSON: `json.loads` and `pd.json_normalize`; Parquet: small, fast, and it keeps types.
- APIs: `requests.get(url, params=..., timeout=...)`, `raise_for_status()`, `.json()`, then a DataFrame. Save what you download.
- Scraping: check `robots.txt` and the terms, identify yourself, go slowly, cache. BeautifulSoup finds the tags; then clean the text, because scraped data is always messy.

## Further reading

- pandas user guide: [IO tools (text, CSV, HDF5, …)](https://pandas.pydata.org/docs/user_guide/io.html).
- [Requests documentation](https://requests.readthedocs.io/): the quickstart.
- [Beautiful Soup documentation](https://www.crummy.com/software/BeautifulSoup/bs4/doc/).
- [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api).

## Navigation

← Previous: [M04-01 The data science lifecycle and roles](../01-data-science-lifecycle-roles/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-03 SQL for data science](../03-sql-data-science/) →
