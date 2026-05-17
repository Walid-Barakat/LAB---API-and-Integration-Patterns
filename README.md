# News Summarizer Lab: API and Integration Patterns

This repository is a complete solution template for the **API and Integration Patterns Lab**. It builds a production-style news summarizer that fetches news articles, summarizes them with OpenAI, analyzes sentiment with Anthropic Claude, uses fallback logic, tracks estimated cost, and respects rate limits.

## What the project does

The app follows this workflow:

```text
User
  ↓
main.py
  ↓
NewsAPI fetches articles
  ↓
NewsSummarizer processes each article
  ↓
OpenAI creates a summary
  ↓
Anthropic analyzes sentiment
  ↓
Fallback logic handles provider failure
  ↓
Cost tracker prints total estimated spend
```

Reliability helpers are included in `reliability.py`:

- Rate limiting
- Exponential backoff
- Jitter
- Circuit breaker

## Folder structure

```text
news-summarizer-lab/
├── .env.example
├── .gitignore
├── README.md
├── lab_summary.md
├── requirements.txt
├── config.py
├── reliability.py
├── news_api.py
├── llm_providers.py
├── summarizer.py
├── test_summarizer.py
├── main.py
├── notebooks/
│   └── news_summarizer_lab.ipynb
├── outputs/
│   └── .gitkeep
├── screenshots/
│   └── .gitkeep
└── scripts/
    └── check_environment.py
```

## Setup on Mac with VS Code

### 1. Open the project in VS Code

```bash
cd news-summarizer-lab
code .
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

```bash
source .venv/bin/activate
```

Your terminal should show `(.venv)`.

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Register the Jupyter kernel

```bash
python -m ipykernel install --user --name news-summarizer-lab --display-name "Python (news-summarizer-lab)"
```

### 7. Create your environment file

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder values.

Do not commit `.env` to GitHub.

## API keys needed

For the full live lab, you need:

```text
OPENAI_API_KEY
ANTHROPIC_API_KEY
NEWS_API_KEY
```

Your coding assistant or Codex key in VS Code helps you write code, but the running app still needs provider API keys in `.env`.

## Check the environment

Run:

```bash
python scripts/check_environment.py
```

Then validate configuration:

```bash
python config.py
```

## Run tests

```bash
pytest test_summarizer.py -v
```

The tests use mocks, so they do not spend API credits.

## Run the app

```bash
python main.py
```

Choose:

```text
category: technology
articles: 3
async: n
```

## Run the notebook

Open:

```text
notebooks/news_summarizer_lab.ipynb
```

In VS Code, select the kernel:

```text
Python (news-summarizer-lab)
```

Then run cells from top to bottom.

## Example output

```text
NEWS SUMMARIZER - Multi-Provider Edition

Fetching 3 articles from category: technology
✓ Fetched 3 articles from News API

Processing: Example technology headline...
 → Summarizing with OpenAI...
 ✓ Summary generated
 → Analyzing sentiment with Anthropic...
 ✓ Sentiment analyzed

COST SUMMARY
Total requests: 6
Total cost: $0.0042
Total tokens: 4,820
```

Your actual output will be different because live news changes.

## Cost analysis

Cost is estimated using token counts and pricing values in `llm_providers.py`.

The app tracks:

- input tokens
- output tokens
- total estimated cost
- average cost per request
- daily budget threshold

To reduce cost:

- process fewer articles
- limit article content length
- use cheaper models
- cache summaries for repeated articles
- run unit tests with mocks instead of live APIs

## File map

| File | Purpose |
|---|---|
| `config.py` | Loads `.env`, validates keys, stores settings |
| `reliability.py` | Rate limiter, backoff with jitter, circuit breaker |
| `news_api.py` | Fetches and normalizes NewsAPI articles |
| `llm_providers.py` | OpenAI + Anthropic clients, fallback support, cost tracking |
| `summarizer.py` | Main summarization and sentiment workflow |
| `main.py` | Interactive command-line app |
| `test_summarizer.py` | Unit tests with mocks |
| `notebooks/news_summarizer_lab.ipynb` | Beginner walkthrough notebook |
| `scripts/check_environment.py` | Checks Python, files, and packages |

## GitHub submission checklist

Before submitting, make sure:

- `.env` is not committed.
- `.env.example` is committed.
- All source files are committed.
- `README.md` explains setup and usage.
- `lab_summary.md` contains one short paragraph.
- Tests pass with `pytest test_summarizer.py -v`.
- You added screenshots or copied terminal output showing tests and main app output.
