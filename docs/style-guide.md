# Style Guide

How every lesson in AI Odyssey is written. These rules come from the master prompt used to generate the lessons, so lessons stay consistent whoever (or whatever) writes them.

## Audience and tone

- Complete beginners. Assume only the lesson's listed prerequisites.
- Friendly, clear and encouraging. Short sentences. Define every term the first time it appears.

## Teaching rules

1. **Intuition first:** a picture or a real-world question, then the idea in words, and only then a formula.
2. **Simple maths:** explain every symbol in plain words. Derivations and proofs go only in an optional **Deep dive** section (collapsed with `<details>`).
3. **From scratch, then library:** implement the core idea in NumPy first where it makes sense, then show the library version (pandas, SciPy, scikit-learn, PyTorch) and check they agree.
4. **Real data:** every lesson uses at least one real dataset, and interprets results in plain language.
5. **Visualize:** at least one static plot (Matplotlib/Seaborn) and one interactive plot (Plotly + ipywidgets). Add a rotatable 3D view whenever it adds insight.
6. **One key picture:** every README has a section "The picture": the one figure from the notebook that carries the idea, with alt text that describes it and a caption that says what to see. Processes and decisions are drawn as Mermaid diagrams.
7. **Common mistakes:** every lesson has a section on them.
8. **Free:** runs on a normal laptop or free Colab. Paid APIs only as clearly marked optional extras. Deep learning uses PyTorch.
9. **Order:** never use a concept before it has been taught. Link back to the lesson that introduced it.

## Self-contained notebooks

Every notebook (lesson, interactive, exercises, solutions) runs on its own, locally or opened directly in Colab:

- There is an **Open in Colab** badge at the top.
- The first cell is a **setup cell**: prerequisites with links, `%pip install -q ...` for anything Colab lacks, imports, random seeds, and the plotting theme defined inline.
- Data loads inside the notebook, from a library or a public URL. If a source can fail (APIs, yfinance), include a small fallback sample.
- Helper functions are defined in the notebook that uses them. There is no shared `utils/` folder. A little repetition is fine.

## Lesson structure

| # | Section | File |
|---|---|---|
| 0 | Header: objectives, prerequisites, estimated time, compute needed | README + lesson |
| 0b | The picture | README |
| 1 | Why it matters | README |
| 2 | Intuition | README + lesson |
| 3 | Definition and formula | README |
| 4 | From scratch | lesson |
| 5 | With libraries | lesson |
| 6 | On real data | lesson |
| 7 | Interactive exploration ("what to try" / "what you should notice") | interactive |
| 8 | Common mistakes | lesson |
| 9 | Optional deep dive | README |
| 10 | Exercises (3–5, easy → hard, plus one open-ended challenge) | exercises + solutions |
| 11 | Summary, further reading, link to next lesson | README + lesson |

## Code style

- Python 3.11+, clear variable names, short cells, comments that explain *why*.
- Set random seeds. Every notebook runs top to bottom in a fresh kernel.
- Never put API keys in notebooks; read them from environment variables.

## Naming

Folders are numbered, lowercase and hyphenated (`01-math/01-statistics/04-skewness/`), so they sort in learning order.
