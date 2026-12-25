# Setting up your environment

*M00 Python for Data Science · Part 0: Foundations · Lesson 1 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/01-setup/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/01-setup/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/01-setup/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/01-setup/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • open and run a notebook in **Google Colab** (no installation)<br>• or install **Python**, create a **virtual environment** and install the course's packages on Windows, macOS or Linux<br>• run notebooks in **VS Code** or **JupyterLab**<br>• run cells, read error messages, and restart the kernel<br>• load your first dataset and draw your first interactive chart |
| **Before you start** | nothing: this is the first lesson |
| **Time** | about 30-60 minutes (Colab: 10 minutes; a local install takes longer) |
| **Compute** | any computer with a web browser; a local install needs about 2 GB of disk space |

## The picture

![Scatter plot of 244 restaurant bills: tips rise from about 1 to 10 dollars as bills rise from 3 to 51 dollars, for lunch and dinner.](images/bigger-bills-bigger-tips.png)

*The first chart you'll make: every dot is one restaurant bill. Three lines of code, real data.*

## Why it matters

Every lesson in this course is a **Jupyter notebook**: a document that mixes explanations, code you can run, and the results (numbers, tables, charts). Getting a working setup once means every later lesson "just runs". You can do the whole course in **Google Colab** in your browser, for free; installing locally is optional, but it's worth learning because it's how real projects work.

## Option A: Google Colab (recommended to start)

1. Click any **Open in Colab** button (like those above).
2. Sign in with a Google account if asked.
3. Run cells with **Shift + Enter**. The first time, Colab asks whether to trust a notebook from GitHub: choose **Run anyway**.
4. To keep your changes, use **File → Save a copy in Drive**.

Everything the course needs for Parts 0-3 is preinstalled on Colab. For the deep-learning parts, switch on a free GPU with **Runtime → Change runtime type → T4 GPU**.

## Option B: your own computer

### 1. Install Python (3.11 or newer)

| System | Steps |
|---|---|
| **Windows** | Download the installer from [python.org/downloads](https://www.python.org/downloads/). On the first screen, **tick "Add python.exe to PATH"**, then click *Install Now*. Open a new *Command Prompt* or *PowerShell* and check with `python --version`. |
| **macOS** | Download the installer from [python.org/downloads](https://www.python.org/downloads/) and run it (or, with Homebrew, `brew install python@3.12`). Open *Terminal* and check with `python3 --version`. |
| **Linux** | Python 3 is usually installed. On Ubuntu/Debian add the extras with `sudo apt install python3 python3-venv python3-pip`. Check with `python3 --version`. |

On macOS and Linux, type `python3` and `pip3` wherever this guide says `python` and `pip` (inside an activated virtual environment, plain `python` works too).

### 2. Get the course files

Either download the ZIP from the [repository page](https://github.com/NirajTarway/ai-odyssey) (*Code → Download ZIP*) and unzip it, or, if you have Git (Lesson 7):

```bash
git clone https://github.com/NirajTarway/ai-odyssey.git
cd ai-odyssey
```

### 3. Create and activate a virtual environment

A **virtual environment** is a private folder of packages for one project, so different projects can't break each other. Create it once, inside the `ai-odyssey` folder:

| System | Create | Activate (every new terminal) |
|---|---|---|
| Windows (PowerShell) | `python -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `python -m venv .venv` | `.venv\Scripts\activate.bat` |
| macOS / Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |

When it's active, your prompt starts with `(.venv)`. If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 4. Install the packages

```bash
python -m pip install --upgrade pip
pip install -r requirements/base.txt
```

`base.txt` covers Parts 0-3 (NumPy, pandas, SciPy, Matplotlib, Seaborn, Plotly, ipywidgets, scikit-learn, JupyterLab...). The [setup guide](../../../SETUP.md) lists the files for the later parts.

### 5. Open the notebooks

- **JupyterLab in the browser:** run `jupyter lab` in the activated terminal; a browser tab opens. Navigate to `00-foundations/00-python/01-setup/lesson.ipynb`.
- **VS Code:** install [VS Code](https://code.visualstudio.com/) and its **Python** and **Jupyter** extensions. Open the `ai-odyssey` folder (*File → Open Folder*), open a notebook, click **Select Kernel** at the top right and choose the Python inside `.venv`.

Then run the lesson's **Check your setup** cell: every line should say OK.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised (Windows) | reinstall Python and tick "Add python.exe to PATH", or use the `py` launcher: `py -m venv .venv` |
| `pip install` fails with a permissions error | make sure the virtual environment is **activated** (`(.venv)` in the prompt); never use `sudo pip` |
| `ModuleNotFoundError` in a notebook | the notebook uses a different Python than your `.venv`: select the `.venv` kernel (VS Code) or start `jupyter lab` from the activated terminal; or run `%pip install <package>` in a cell and restart the kernel |
| Sliders and dropdowns don't appear | widgets need a **running** notebook: run the cell in Colab, JupyterLab or VS Code. In JupyterLab, make sure `ipywidgets` is installed in the same environment |
| Plotly charts are blank in VS Code or JupyterLab | update the Jupyter extension / JupyterLab, or add `import plotly.io as pio; pio.renderers.default = "notebook"` |
| Colab says "Runtime disconnected" | Colab stops idle sessions after a while: reconnect and run all cells again (your saved copy is safe in Drive) |
| Results look wrong after editing cells | restart the kernel and **run all cells from the top**: the kernel remembers the order you ran things in, not the order on screen |

## Summary

- **Colab** needs no installation: open, sign in, Shift + Enter.
- **Locally**: install Python, create and activate a `.venv`, `pip install -r requirements/base.txt`, then use JupyterLab or VS Code.
- A notebook has **text and code cells**; the **kernel** runs code and remembers results in the order you ran them.
- **Read the last line of an error** first; restart and run all when in doubt.

## Further reading

- [Google Colab: welcome notebook](https://colab.research.google.com/notebooks/intro.ipynb) (a tour of Colab's features).
- [Python Packaging User Guide: virtual environments](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).
- [VS Code: Jupyter notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks).
- [Markdown guide: basic syntax](https://www.markdownguide.org/basic-syntax/) (for text cells).
- Data: restaurant tips (Bryant and Smith, 1995), from seaborn's online collection or bundled with Plotly.

## Navigation

↑ [M00 Python for Data Science](../) · Next: [M00-02 Python basics](../02-python-basics/) →
