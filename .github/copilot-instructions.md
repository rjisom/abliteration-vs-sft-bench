# Project instructions

- Keep benchmark runs reproducible: capture experiment name, dataset example ID, condition, model ID, and usage metadata.
- Never commit API keys, private datasets, or generated results. Keep credentials in environment variables.
- Keep provider-specific behavior inside `model_bench.providers`; do not assume Nexus APIs without documented endpoints.
- Distinguish measured inference metrics from separately reported training costs and durations.
- Do not implement model-weight modification procedures in this evaluation harness; evaluate model variants that are already available to the user.
- Add or update tests for changes to parsing, cost estimates, and benchmark record generation.
