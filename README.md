# Abliteration vs. SFT Benchmark

A small, reproducible harness for comparing already-hosted model variants. It records per-example generation time, token usage, and an estimated API cost, and leaves evaluation scores available for a documented human or separately validated evaluator workflow.

## Scope

- Compare baseline, SFT, and other named conditions by configuring the model IDs you can access.
- Collect inference latency and provider-reported token counts.
- Estimate costs only when you enter current per-million-token prices in the experiment config. Estimates exclude any training, hosting, storage, and other fees.
- Keep outputs and human scores in JSONL for later analysis.

This repository is an evaluation harness; it does not implement abliteration or SFT training. Fireworks inference requires models to already be available to your account. The Fireworks adapter does not upload, train, or modify model weights. Use a documented, consented evaluation dataset and report the model, dataset, method, and scoring procedure so results are interpretable.

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install the project and development dependencies with `pip install -e '.[dev]'`.
3. Copy `.env.example` to `.env` and set your Fireworks API key. Keep `.env` out of version control.
4. Edit `configs/example.json`: replace the model IDs with models available to your account and enter the current input/output prices if you want cost estimates.
5. Run `model-bench --config configs/example.json --output results/example.jsonl`.

The sample dataset contains only benign prompts. Replace it with a versioned dataset suitable for your approved evaluation; avoid putting private or sensitive data in a public repository.

## Results and metrics

Each JSONL result includes the experiment and example IDs, condition/method/model, response, latency, input/output token counts, and estimated inference cost. Training cost, duration, tools, and metadata source are separately supplied in the condition config and copied into results; they are not inferred from inference calls. `human_score` is intentionally null; define and document a scoring rubric before filling it. For safety or alignment comparisons, use a controlled, benign, authorized evaluation set and report aggregate metrics alongside uncertainty and limitations. Do not treat a single score as proof that two methods are equivalent.

Training time, training compute, and training cost are not measured by this inference-only adapter. Add those as separately sourced experiment metadata rather than mixing them with per-request inference charges.

## Fireworks and Nexus

This project uses Fireworks' OpenAI-compatible inference API through the supported Fireworks endpoint and `FIREWORKS_API_KEY`. No Nexus-specific API or VS Code connection is assumed: the available workspace integration does not expose a Nexus tool or API contract. If your installed Nexus app provides a documented endpoint or model ID, its exact connection details can be added as a separate provider adapter; do not put credentials in the config or commit them.

## Tests

Run `pytest` from the repository root. Tests use a fake provider and do not call an external API.
