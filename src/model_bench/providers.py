"""Inference provider adapters."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI


@dataclass(frozen=True)
class Generation:
    text: str
    latency_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None


class Provider(Protocol):
    def generate(self, model: str, prompt: str, max_tokens: int) -> Generation:
        """Generate one response and return timing and usage when available."""


class FireworksProvider:
    """OpenAI-compatible Fireworks inference adapter."""

    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.getenv("FIREWORKS_API_KEY")
        if not key:
            raise ValueError("Set FIREWORKS_API_KEY before running a Fireworks experiment.")
        self.client = OpenAI(
            api_key=key,
            base_url="https://api.fireworks.ai/inference/v1",
        )

    def generate(self, model: str, prompt: str, max_tokens: int) -> Generation:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        elapsed = time.perf_counter() - started
        content = response.choices[0].message.content or ""
        usage = response.usage
        return Generation(
            text=content,
            latency_seconds=elapsed,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
