# Setup

## Option 1: Google Colab (recommended to start)

Nothing to install. Open any notebook and click **Open in Colab**. Each notebook's first cell installs whatever it needs.

For Part 4 (Deep Learning) and Part 5 fine-tuning, switch on a free GPU: **Runtime → Change runtime type → T4 GPU**.

## Option 2: Run locally

1. Install **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/).
2. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/ai-odyssey.git
   cd ai-odyssey
   ```
3. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
4. Install the packages for the part you're working on:

   | Parts | Command |
   |---|---|
   | 0–3 (Python, Math, Data Science, ML) | `pip install -r requirements/base.txt` |
   | 4 (Deep Learning) | `pip install -r requirements/dl.txt` |
   | 5 (LLMs & AI) | `pip install -r requirements/llm.txt` |
   | 6 (Production) | `pip install -r requirements/prod.txt` |

   Each file includes the ones before it, so `llm.txt` installs everything for Parts 0–5.
5. Start Jupyter (or open the notebook in VS Code):
   ```bash
   jupyter lab
   ```

## Part 5: local LLMs

Part 5 uses free local models through [Ollama](https://ollama.com/). Install it, then pull a small model, for example:

```bash
ollama pull llama3.2:3b
```

A 3B-parameter model needs about 4 GB of free RAM. If your machine is too small, the lessons also explain how to use Colab instead.

Hosted APIs (Claude, OpenAI) are optional. If you use them, keep your API key in an environment variable and **never commit it**.
