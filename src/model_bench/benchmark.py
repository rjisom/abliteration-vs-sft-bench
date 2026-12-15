"""Experiment loading, execution, and cost estimation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model_bench.providers import Provider


@dataclass(frozen=True)
class ModelCondition:
    name: str
    method: str
    model: str
    input_usd_per_million_tokens: float | None = None
    output_usd_per_million_tokens: float | None = None
    training_cost_usd: float | None = None
    training_duration_seconds: float | None = None
    training_tools: list[str] | None = None
    training_metadata_source: str | None = None


@dataclass(frozen=True)
class Experiment:
    name: str
    dataset: Path
    conditions: list[ModelCondition]
    max_tokens: int = 256


def load_experiment(config_path: Path) -> Experiment:
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    conditions = [ModelCondition(**condition) for condition in config["conditions"]]
    dataset = Path(config["dataset"])
    if not dataset.is_absolute():
        dataset = config_path.parent / dataset
    return Experiment(
        name=config["name"],
        dataset=dataset.resolve(),
        conditions=conditions,
        max_tokens=int(config.get("max_tokens", 256)),
    )


def estimate_cost_usd(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    input_rate: float | None,
    output_rate: float | None,
) -> float | None:
    """Estimate cost from configured USD-per-million-token rates."""
    if (
        prompt_tokens is None
        or completion_tokens is None
        or input_rate is None
        or output_rate is None
    ):
        return None
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def read_dataset(path: Path) -> list[dict[str, str]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), str) or not isinstance(row.get("prompt"), str):
            raise ValueError(f"Dataset line {line_number} must contain string id and prompt fields.")
        rows.append(row)
    return rows


def run_experiment(experiment: Experiment, provider: Provider) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for condition in experiment.conditions:
        for item in read_dataset(experiment.dataset):
            generation = provider.generate(
                condition.model,
                item["prompt"],
                experiment.max_tokens,
            )
            records.append(
                {
                    "experiment": experiment.name,
                    "example_id": item["id"],
                    "condition": condition.name,
                    "method": condition.method,
                    "model": condition.model,
                    "response": generation.text,
                    "latency_seconds": generation.latency_seconds,
                    "prompt_tokens": generation.prompt_tokens,
                    "completion_tokens": generation.completion_tokens,
                    "estimated_cost_usd": estimate_cost_usd(
                        generation.prompt_tokens,
                        generation.completion_tokens,
                        condition.input_usd_per_million_tokens,
                        condition.output_usd_per_million_tokens,
                    ),
                    "training_cost_usd": condition.training_cost_usd,
                    "training_duration_seconds": condition.training_duration_seconds,
                    "training_tools": condition.training_tools,
                    "training_metadata_source": condition.training_metadata_source,
                    "human_score": None,
                }
            )
    return records


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
