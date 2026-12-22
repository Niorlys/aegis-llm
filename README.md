# Aegis LLM

A multi-layer LLM gateway with fallback routing across OpenAI and Gemini. Early development: the gateway works in process, but has no HTTP API yet.

## Install

Aegis requires Python 3.14 or later. Run all commands from the repository root.

### With uv (recommended)

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync --locked
```

This creates `.venv` with the exact locked versions, including development tools. If Python 3.14 is missing, uv downloads it.

### With pip

Install Python 3.14 first, then:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
```

On Windows, use `py -3.14` instead of `python3.14` and `.venv\Scripts\python` instead of `.venv/bin/python`.

This installs runtime dependencies only. Use uv to get the development tools.

## Configure

```bash
cp .env.example .env
```

Then replace the placeholder keys in `.env`. Git ignores that file.

## Check your changes

```bash
uv run ruff format
uv run ruff check
uv run mypy
uv run pytest
```

CI runs the same checks.

The default tests need no API keys and make no paid calls. To also try the real OpenAI and Gemini APIs, which costs a small amount, run:

```bash
uv run --env-file .env pytest -m live
```

## Change dependencies

`uv.lock` is the source of truth. `requirements.txt` is generated from it, so never edit it by hand.

```bash
uv add <package>          # or: uv add --dev <package>
uv export --locked --no-dev --no-emit-project -o requirements.txt
```

Commit `pyproject.toml`, `uv.lock` and `requirements.txt` together. CI fails if they do not match.
