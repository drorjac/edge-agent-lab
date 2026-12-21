# 04 · Applied ML evaluation: agents under attack, and noisy user profiles

Two self-contained projects on a shared core (`core/`). Each has its own README, configs, tests,
`make run` and results.

| Project | What it does | Role it targets |
|---|---|---|
| [`agentic_ops/`](agentic_ops) | An agent operates a simulated 6-node network with tools (query telemetry, change config, open incident) to meet an SLA. It compares a scripted runbook, PPO and an LLM agent (local open model or text mocks) under misleading telemetry, prompt injection in tool outputs, and distribution shift. Reports success rate, cost and failure modes with CIs. | AWS Applied Scientist, Agentic AI; Microsoft AI Red Team |
| [`noisy_profiles/`](noisy_profiles) | Long-term user profiles from sparse, noisy event streams: popularity, BPR-MF, SASRec, text-embedding profiles and a hybrid, on synthetic streams with known ground truth and on MovieLens-1M. Leakage-checked time splits; Recall/NDCG, calibration and cold start; robustness to injected noise and fake users. | Amazon Applied Scientist, Personalization |

One-page results: [agentic_ops](agentic_ops/RESULTS.md), [noisy_profiles](noisy_profiles/RESULTS.md). All
results were run locally on a laptop CPU with open models and open data. No paid API was called.

A third project from the same build lives in FieldSense, because it is about sensor data:
[**sensor_reasoning**](https://github.com/drorjac/FieldSense/tree/main/projects/llm_eval/sensor_reasoning). It tests whether LLMs and tool-using LLM agents reason about
physical sensor data or exploit shortcuts. It uses the same shared core.

## Shared core (`core/`, import name `labcore`)

The shared core holds code that more than one project uses:
- seeding;
- YAML config with overrides;
- logging;
- leakage-checked time splits;
- ranking and calibration metrics;
- bootstrap CIs and paired tests (exact McNemar, sign-flip permutation, Holm);
- the figure style;
- resumable JSONL run records;
- LLM adapters with a hard budget cap (keys from environment variables only).

## Quick start

```bash
cd projects/04-applied-ml-eval
python -m venv .venv && source .venv/bin/activate
make install      # core + every project, editable, with test extras
make test-all     # offline: no API key, no downloads
make run-all      # each project's offline smoke run
```

CI (`.github/workflows/applied-ml-eval.yml` at the repository root) runs lint, type checks, tests and the
smoke run for `core` and both projects on Python 3.10 and 3.12.

## Licence

MIT (the repository's `LICENSE`). Third-party data keeps its own licence; see each project's README.
