# Privacy

Traces hold customer data, and drafting, clustering, proposing and judging send parts of them to a
model. By default every model call goes through a filter: emails, phone numbers, card numbers
(Luhn-checked), US social security numbers, IP addresses and secrets (API keys, bearer tokens,
JWTs, private keys, Stripe keys and webhook signing secrets) become placeholders such as
`<email_1>` before the prompt leaves your machine. The same value keeps the same placeholder, so the
model can still tell two mentions of one customer apart, and placeholders in the reply are put back
locally, so a drafted test keeps the real values.

```toml
[privacy]
pii = ["secret", "email", "card", "ssn", "phone", "ip"]   # the default; [] turns it off
patterns = { account = "ACC-\\d{8}" }                     # your own formats
```

Pattern matching is a floor, not a guarantee: names and street addresses are not caught. For data
that must not leave your infrastructure, use a model you host (`openai:<model>@http://...` works
with vLLM, Ollama and other OpenAI-compatible servers). Traces themselves stay in your own files;
`fiden push` sends ids, numbers and fiden's own reasons, through this same filter; a gate run's
inputs, outputs, scorer details and error texts only with `--include-content` (see Writing results
back).

## End-user ids

A production trace's user id is hashed before it is stored (`u_` and 16 hex characters of
HMAC-SHA256, keyed by `FIDEN_USER_ID_SALT` when set), by the SDK and by `fiden import` and `fiden
collect`. `[privacy] user_ids = "keep"` stores raw ids, `"drop"` none. See
[Production context](production-context.md).

