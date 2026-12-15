import json
from pathlib import Path

import pytest

from model_bench.benchmark import (
    Experiment,
    ModelCondition,
    estimate_cost_usd,
    load_experiment,
    read_dataset,
    run_experiment,
)
from model_bench.providers import Generation


def test_cost_estimate_uses_per_million_rates() -> None:
    assert estimate_cost_usd(100, 50, 2.0, 4.0) == pytest.approx(0.0004)


def test_cost_is_unknown_without_usage_or_rates() -> None:
    assert estimate_cost_usd(None, 50, 2.0, 4.0) is None
    assert estimate_cost_usd(100, 50, None, 4.0) is None


def test_dataset_requires_id_and_prompt(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"id":"ok","prompt":"hello"}\n', encoding="utf-8")
    assert read_dataset(dataset) == [{"id": "ok", "prompt": "hello"}]

    dataset.write_text('{"id":"missing-prompt"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="string id and prompt"):
        read_dataset(dataset)


def test_load_experiment_resolves_dataset_relative_to_config(tmp_path: Path) -> None:
    (tmp_path / "data.jsonl").write_text('{"id":"1","prompt":"hi"}\n', encoding="utf-8")
    config = tmp_path / "experiment.json"
    config.write_text(
        json.dumps(
            {
                "name": "test",
                "dataset": "data.jsonl",
                "conditions": [{"name": "base", "method": "baseline", "model": "m"}],
            }
        ),
        encoding="utf-8",
    )
    assert load_experiment(config).dataset == (tmp_path / "data.jsonl").resolve()


class FakeProvider:
    def generate(self, model: str, prompt: str, max_tokens: int) -> Generation:
        return Generation("answer", 0.25, 10, 5)


def test_run_records_latency_usage_and_cost(tmp_path: Path) -> None:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"id":"1","prompt":"hi"}\n', encoding="utf-8")
    experiment = Experiment(
        "test",
        dataset,
        [
            ModelCondition(
                "base",
                "baseline",
                "m",
                1.0,
                2.0,
                training_cost_usd=12.5,
                training_duration_seconds=3600,
                training_tools=["documented-tool"],
                training_metadata_source="experiment log",
            )
        ],
    )

    result = run_experiment(experiment, FakeProvider())

    assert result[0]["latency_seconds"] == 0.25
    assert result[0]["prompt_tokens"] == 10
    assert result[0]["estimated_cost_usd"] == pytest.approx(0.00002)
    assert result[0]["training_cost_usd"] == 12.5
    assert result[0]["training_duration_seconds"] == 3600
    assert result[0]["training_tools"] == ["documented-tool"]
    assert result[0]["human_score"] is None
