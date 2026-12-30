# Benchmarks
Hardware: Mac Studio M4 Max, 36 GB. Date: 2026-12-29. Warmups discarded (3 rounds each). Same synthetic audio prompts for both systems.

## Single turn (n=7 measured)
First-audio median: Vibherpunk relay 1,228 ms (range 1,087–1,465); MiniCPM-o 5.5 local 1,238 ms (1,145–1,286). Tie.
Correctness 7/7 both. 30 s silence clean both. Barge-in: relay 5/5, median stop 827 ms; MiniCPM gated pilot p50 stop 706 ms (n=10, separate run).

## Consecutive conversation (n=4 turns, same session/prompts)
Prompts: introduce name+favorite color -> recall -> correction -> new+old color.
First-audio median: relay 1,861 ms; MiniCPM 1,208 ms. Complete-turn median: relay 6,396 ms; MiniCPM 3,652 ms (shorter spoken answers).
Clean completion: relay 4/4; MiniCPM 2/4 (turns 3–4 truncated mid-answer despite knowing the answer).

## Caveats
Small n, one machine, synthetic audio, MiniCPM Q4_K_M GGUF with memory headroom enforced (Qwen4 unloaded; they cannot co-reside in 36 GB). Relay lane model is a hosted fast model; ears/voice are local.

The harness in `bench/` probes lane first-token latency only. It cannot
reproduce the end-to-end numbers above, which were measured speech-end ->
first-audio with synthetic WAV prompts through the full loop. Use the
probe to compare lane endpoints, not to verify this table. Publish your
losses too.
