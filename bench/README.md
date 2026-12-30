# Benchmark harness
`latency_probe.py` measures first-token latency of an OpenAI-compatible streaming endpoint (the conversation lane) over N warm rounds and prints median/range. That is all it measures: it does not run the voice loop and cannot reproduce the end-to-end table in ../BENCHMARKS.md (speech-end -> first audio, measured with synthetic WAV prompts). Discard warmups. Publish losses.
