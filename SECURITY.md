# Security

## Reporting
Report vulnerabilities privately through GitHub private vulnerability
reporting on this repository (Security tab -> "Report a vulnerability").
Do not post keys, transcripts, or exploit details in public issues.

## What this program can reach
- Microphone and speakers on your Mac (desk loop only in v0.1.0).
- Exactly one conversation-lane endpoint that you configure: a loopback
  OpenAI-compatible server, or https://openrouter.ai/api/v1.
- Optionally, one delegation endpoint you configure
  (`HERMES_WORKER_URL`, https or loopback): an OpenAI-shaped POST to your
  own agent harness. The harness owns tools and permissions. This program
  has no built-in file, shell, or web tools, and no mobile server.

## Key handling
Keys live only in `./.env` (chmod 600) or your shell environment. Only
the documented keys in `templates/hermes.env.example` are read from
`.env` (allowlisted loader); no other app's env file is read. A key is
attached only by exact host match over https or to loopback: lookalike
hosts and unknown hosts get no key, cleartext http to a known provider
is refused, and the delegation key is sent only to the exact configured
harness URL. Redirects are refused on every outbound request (lane,
delegation, doctor, bench probe), so a key or transcript/task payload
is never re-sent to a redirect target on another host or over
cleartext. A configured endpoint receives its own key — only configure
endpoints you trust. There is no silent fallback from a local lane to a
cloud provider. On the cloud lane, OpenRouter routes the model you
chose to its upstream providers; this program sets no provider order
or fallback preference, so transcripts on that lane go to OpenRouter
and the upstream provider serving your model.

## Transcript retention
Session events, including transcript text (first 200 characters) and
spoken/dispatch text (first 300 characters), are appended locally to
`logs/metrics.jsonl` and echoed to the console. The log directory is
created mode 0700 and the file mode 0600; a pre-existing directory's
permissions are never changed, and a symlinked log directory or file is
refused. Nothing is uploaded by this program; transcripts leave the
machine only to the lane/harness endpoints you configured. Opt out
entirely with `VIBHERPUNK_TRANSCRIPT_LOG=off` in `.env`: no log file is
created and no transcript/event payload is printed to the console or
kept in the in-memory event list. Delete `logs/` to erase retained
transcripts.

## Wake word
Not a v0.1.0 feature. It is forced off and unreachable through documented
configuration; the dormant gate code fails closed (mic audio swallowed)
if it were ever armed with a broken detector.
