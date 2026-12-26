# Aegis LLM

A multi-layer LLM gateway with fallback routing across OpenAI and Gemini. Early development: it generates text over HTTP, complete or streamed, without client authentication yet.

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

[aegis.toml](aegis.toml) defines the models that clients can use, and which deployments serve them. Set `AEGIS_CONFIG` to use a different file.

## Run

```bash
uv run --env-file .env uvicorn --factory aegis_llm.api.app:create_app_from_environment
```

The interactive documentation is at <http://127.0.0.1:8000/docs>. It includes an example of every error.

```bash
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/text-generations \
  --json '{"model": "chat", "prompt": "Write a haiku about the sea."}'
```

Before exposing the server beyond your machine, read the [known gaps](#known-gaps).

### Stream the answer

Set `stream` to `true` to receive the text as server-sent events while it is generated. In `GET /v1/models`, `streaming_operations` shows which models support it.

```bash
curl --no-buffer http://127.0.0.1:8000/v1/text-generations \
  --json '{"model": "chat", "prompt": "Write a haiku about the sea.", "stream": true}'
```

```text
event: delta
data: {"text":"Salt wind, "}

event: delta
data: {"text":"endless blue"}

event: end
data: {"finish_reason":"stop","usage":{"input_tokens":12,"output_tokens":48}}
```

| Event | Meaning |
| --- | --- |
| `delta` | The next piece of text. Join them in order. |
| `end` | The model stopped, and `finish_reason` says why. Always the last event. |
| `error` | The answer was interrupted. Always the last event, with the same `error` object as other failures. |

**Check that `end` arrives.** If the stream stops without it, treat the text as partial. Failures before the first event are ordinary JSON errors with their usual status code.

## Circuit breaker

Fallback rescues one request when a provider fails. The circuit breaker helps the requests after it: it remembers that a deployment has been failing and skips it, so that they do not repeat the same wait.

Each deployment has its own circuit, which is in one of three states:

| State | What happens |
| --- | --- |
| Closed | Normal. Requests use the deployment. |
| Open | The deployment failed 5 times in a row. Requests skip it for 30 seconds and go straight to the next one. |
| Half-open | The pause is over. One request at a time tries the deployment. Success closes the circuit, and a temporary failure opens it again. |

What counts toward the 5 failures:

| Outcome | Effect |
| --- | --- |
| Timeout, connection failure, provider outage or rate limit | Counts as a failure, even if a stream had already started. |
| Complete answer, including a refusal or one cut off by the token limit | Resets the count. |
| Invalid request, rejected credentials, client disconnect or expired request deadline | Ignored. It does not show whether the provider is healthy. |

Single responses and streams share the count. When a stream tries a half-open deployment, its first text is enough to let other requests in. Until a request succeeds, one more failure opens the circuit again.

To change the limits, add these settings at the top of `aegis.toml`, above `[routes.chat]`. The values shown are the defaults:

```toml
circuit_failure_threshold = 5
circuit_pause_seconds = 30
```

Know its limits:

- **All deployments can be paused at once.** Requests for that model then fail immediately with `all_deployments_failed`, even if a provider has just recovered.
- **Impatient clients can hide an outage.** If clients always disconnect before Aegis's own time limit, a hanging provider never counts as failing.
- **The state is not shared.** Each server process counts separately, and forgets everything when it restarts.

## Logs

The server writes one JSON object per line to standard error. A request that fell back looks like this, without the `time` field that every line starts with:

```json
{"level": "WARNING", "event": "attempt", "request_id": "5f0c…", "deployment": "openai-primary", "outcome": "timeout", "cause": "TimeoutError", "duration_seconds": 25.0, "ttft_seconds": null}
{"level": "INFO", "event": "attempt", "request_id": "5f0c…", "deployment": "gemini-backup", "outcome": "success", "cause": null, "duration_seconds": 1.2, "ttft_seconds": null}
{"level": "INFO", "event": "request", "request_id": "5f0c…", "model": "chat", "operation": "text_generation", "delivery_mode": "single", "outcome": "success", "cause": null, "duration_seconds": 26.2, "ttft_seconds": null}
```

| Event | Meaning |
| --- | --- |
| `request` | A request ended. |
| `attempt` | A call to one deployment ended. |
| `attempt_skipped` | A deployment was not called, because its circuit is open. |
| `circuit_opened`, `circuit_closed` | The [circuit breaker](#circuit-breaker) paused a deployment, or started using it again. |
| `crash` | The API itself failed, which is a bug in Aegis. |

- **`request_id`** links the lines of one request. Clients receive it in the `X-Request-ID` header of every response, so ask for it when someone reports a problem.
- **`outcome`** is `success`, `abandoned` if the client left, or an error code. A `request` that failed with a `ttft_seconds` value had already sent part of its answer.
- **`ttft_seconds`** is the time to first text. Only streams have it.
- **`cause`** is the type of the underlying exception, never its message.
- **`location`** is the module and line of Aegis code where a `crash` happened.

Prompts, answers, API keys and provider messages are never logged. Requests rejected before they reach the gateway, such as those with an invalid body, appear only in the web server's own access log, which is plain text and has no request ID.

## Known gaps

- **No client authentication.** Anyone who can reach the server can use every model and spend your provider budget. Keep it on a trusted network.
- **No rate limits or budgets.** Prompt and output sizes are limited per request, but the number of requests is not.
- **No limit on the raw request size.** The prompt limit applies only after the whole body has been read. Put a proxy with a body size limit in front of the server.
- **No time limit on slow readers.** A client that stays connected but stops reading a stream can hold its provider connection open past the request time limit.
- **No automatic retries.** Each deployment is tried at most once per request.

## Design trade-offs

### Cost

- **Fallback can cost more than the first choice.** You may pay for both attempts, and the backup may be more expensive. Only put deployments in the same route if you accept the cost of each.
- **Disconnecting may not avoid the charge.** When a client leaves, Aegis closes the provider connection and stops falling back, but the provider may still bill for work it has started.
- **Late answers are discarded.** An answer that arrives after its attempt's time limit is dropped, even if the request has time left. This keeps time limits predictable, but you may pay for the dropped answer.
- **Empty answers count as failures.** If a model reports that it finished but returns no text, Aegis tries the next deployment. Refusals and answers cut off by the token limit may be empty.
- **Hidden reasoning counts toward `max_output_tokens`.** A low limit can use up the tokens before any visible text appears.

### Failures

- **A deployment that keeps failing is paused.** See [Circuit breaker](#circuit-breaker).
- **A stream that has started never falls back.** Another model's text would not continue the same answer, so the client gets an `error` event and can try again.
- **Configuration mistakes stop the request.** Aegis does not fall back when a provider rejects its credentials or model name, so that the mistake is noticed.
- **Refusals are successful responses.** They have the finish reason `refusal` and never trigger fallback.
- **Time limits are cooperative.** Aegis cancels a slow provider call, but cannot force it to stop. A response can be late if the call is slow to clean up.

### Provider settings

- **OpenAI is asked not to store responses.** Aegis sends `store=false`, because OpenAI otherwise keeps them for later retrieval.
- **Environment variables cannot change the endpoint or API key that a deployment uses.** The OpenAI SDK still reads `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID`, which can affect billing, and adds other headers from `OPENAI_CUSTOM_HEADERS`. Standard proxy variables such as `HTTPS_PROXY` also apply.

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
