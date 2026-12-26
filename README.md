# Aegis LLM

A multi-layer LLM gateway with fallback routing across OpenAI and Gemini. Early development: it generates text over HTTP, complete or streamed, without client authentication yet.

## What it supports

Aegis has one operation so far: `text_generation`, which turns a text prompt into text. Clients choose how to receive the answer:

| Delivery mode | How to ask for it | What arrives | OpenAI | Gemini |
| --- | --- | --- | --- | --- |
| `single` | The default | The complete answer as JSON | Yes | Yes |
| `stream` | `"stream": true` | The text [while it is generated](#stream-the-answer) | Yes | Yes |

A request can contain:

| Field | Meaning |
| --- | --- |
| `model` | Required. A name from `GET /v1/models`, not a provider's model name. |
| `prompt` | Required. Up to 100,000 characters. |
| `max_output_tokens` | From 16 to 16,384. The default is 4,096. |
| `stream` | `true` or `false`, which is the default. |

**Anything else is rejected**, never silently ignored. That includes system prompts, earlier messages of a conversation, images, tools and settings such as `temperature`.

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

Aegis tries the deployments of a model in order of `priority`, lowest number first, and skips those that do not list the requested delivery mode in their `capabilities`.

To change the time limits, add these settings at the top of `aegis.toml`, above `[routes.chat]`. The values shown are the defaults:

```toml
# The whole request, including fallback
request_timeout_seconds = 60
# One attempt at a complete answer. Must be shorter than the whole request
attempt_timeout_seconds = 25
# The first text of a stream. Must not be longer than an attempt
ttft_timeout_seconds = 20
```

Once a stream's first text has arrived, only the limit for the whole request applies. Models that reason before they answer can need most of the time for the first text.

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

The answer's `finish_reason` is `stop` if it is complete, `length` if the token limit cut it off, or `refusal` if the model declined.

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

### Handle errors

Every error has the same shape. Base your error handling on `code`, because the wording of `message` may change:

```json
{"error": {"code": "unknown_model", "message": "The requested model does not exist.", "details": []}}
```

| Status | `code` | What to do |
| --- | --- | --- |
| 404 | `unknown_model` | Use a name from `GET /v1/models`. |
| 422 | `invalid_request` | Correct the request. `details` names the fields if Aegis found the problem, and is empty if the provider did. |
| 422 | `unsupported_capability` | Choose another delivery mode or model. |
| 500 | `provider_authentication`, `misconfigured_deployment` | The operator must correct a key or the configuration. |
| 500 | `internal` | Report it, with the `X-Request-ID` header. |
| 503 | `all_deployments_failed` | Try again later. |
| 504 | `deadline_exceeded` | Try again, or ask for a shorter answer. |

Aegis falls back to the next deployment after a timeout, a connection failure, a provider outage or a rate limit. Other failures end the request, because another provider would not solve them or would hide a mistake.

An `error` event inside a stream has the same shape, but the status is already 200. Its `code` can also name the provider's failure: `timeout`, `connection`, `upstream_unavailable` or `rate_limited`.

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

## Metrics

`GET /metrics` shows the same measurements added up since the server started, in the format that [Prometheus](https://prometheus.io) collects. Use the logs to investigate one request, and the metrics to see trends.

```bash
curl http://127.0.0.1:8000/metrics
```

| Metric | Labels | Meaning |
| --- | --- | --- |
| `aegis_request_duration_seconds` | `model`, `operation`, `delivery_mode`, `outcome` | Time until a request ended. |
| `aegis_request_ttft_seconds` | `model`, `operation`, `delivery_mode` | Time to the first text of a stream. |
| `aegis_attempt_duration_seconds` | `deployment`, `outcome` | Time until a call to one deployment ended. |
| `aegis_attempt_ttft_seconds` | `deployment` | Time to the first text of one streamed call. |
| `aegis_fallbacks_total` | `model` | Requests that a backup answered completely, after another deployment failed or was skipped. |
| `aegis_attempts_skipped_total` | `deployment` | Calls not made, because the circuit was open. |
| `aegis_circuit_open` | `deployment` | 1 from the moment a deployment is paused until it answers again, otherwise 0. |
| `aegis_crashes_total` | | Failures of the API itself, which are bugs in Aegis. |

Each metric that measures time also counts, in the series ending in `_count`. `outcome` has the same values as in the logs. For example, in Prometheus:

```promql
# Share of requests that did not succeed
# "or vector(0)" keeps it working when nothing has succeeded yet
1 - (sum(rate(aegis_request_duration_seconds_count{outcome="success"}[5m])) or vector(0)) / sum(rate(aegis_request_duration_seconds_count[5m]))

# Why attempts fail, per deployment
sum by (deployment, outcome) (rate(aegis_attempt_duration_seconds_count{outcome!="success"}[5m]))

# Time to first text that 95% of streams stay under
histogram_quantile(0.95, sum by (le) (rate(aegis_request_ttft_seconds_bucket[5m])))
```

- **Requests rejected before the gateway are not counted**, such as those with an invalid body.
- **`model` is empty for unknown models**, because the name is the client's own text.
- **Each server process counts separately.** With several Uvicorn workers, every visit shows only one of them.

## Benchmark

How much delay does Aegis add? On an Apple M4 with Python 3.14, between 1 and 4 milliseconds per call:

| Measured | Calls per second | Direct | Aegis | Added | Added (p95) |
| --- | --- | --- | --- | --- | --- |
| Complete answer | 10 | 102.3 | 106.0 | 3.7 | 4.1 |
| First text of a stream | 10 | 100.3 | 101.4 | 1.1 | 1.4 |
| Whole stream | 10 | 138.4 | 139.6 | 1.2 | 1.7 |
| Complete answer | 50 | 101.8 | 105.3 | 3.5 | 4.4 |
| First text of a stream | 50 | 100.3 | 101.3 | 1.0 | 1.3 |
| Whole stream | 50 | 138.4 | 139.5 | 1.1 | 1.3 |
| Complete answer | 200 | 100.5 | 101.4 | 0.9 | 1.0 |
| First text of a stream | 200 | 100.4 | 101.6 | 1.2 | 1.3 |
| Whole stream | 200 | 138.5 | 139.8 | 1.3 | 1.4 |

Times are medians in milliseconds. The last column is the difference between the 95th percentiles, which shows how the slowest calls compare.

To repeat it, which takes about a minute, needs no API keys and costs nothing:

```bash
uv run python benchmarks/overhead.py
```

The same HTTP client calls a fake provider directly and through Aegis, in turns. The provider always takes 100 ms to start answering, and streams 20 pieces of text 2 ms apart. Close other programs first, because they affect the result.

What the numbers leave out:

- **Your network.** Client, gateway and provider run on one machine. A gateway elsewhere adds the travel time to it.
- **New connections.** They are opened before measuring starts.
- **The gateway's limit.** 200 calls per second is the highest rate tested, with one server process. It is not the maximum.
- **Failures.** Nothing falls back here.

## Outage demo

Watch Aegis survive an outage of its main provider. The demo takes about 10 seconds, needs no API keys and costs nothing, because both providers are local fakes:

```bash
uv run python benchmarks/outage_demo.py
```

```text
1. Both providers work
   Call  1: 0.06 s  Hello from OpenAI  (OpenAI: success)
   Call  2: 0.00 s  Hello from OpenAI  (OpenAI: success)

2. OpenAI stops answering, so each call waits before falling back
   Call  3: 1.04 s  Hello from Gemini  (OpenAI: timeout)
   Call  4: 1.01 s  Hello from Gemini  (OpenAI: timeout)
   Call  5: 1.01 s  Hello from Gemini  (OpenAI: timeout)

3. After 3 failures, Aegis stops asking OpenAI
   Call  6: 0.01 s  Hello from Gemini  (OpenAI: skipped)
   Call  7: 0.01 s  Hello from Gemini  (OpenAI: skipped)
   Call  8: 0.00 s  Hello from Gemini  (OpenAI: skipped)

4. OpenAI recovers, and its 3-second pause ends
   Call  9: 0.01 s  Hello from OpenAI  (OpenAI: success)
   Call 10: 0.00 s  Hello from OpenAI  (OpenAI: success)
```

It ends with the gateway's [metrics](#metrics) for the same calls. Every step checks its own result, so the demo stops with an error if Aegis behaves differently.

The time limits are much shorter than the defaults. With those, a silent provider delays each call by 25 seconds until the fifth failure pauses it for 30 seconds.

## Known gaps

- **No client authentication.** Anyone who can reach the server can use every model and spend your provider budget. They can also read `/metrics`, which reveals your deployment names and traffic. Keep the server on a trusted network.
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
