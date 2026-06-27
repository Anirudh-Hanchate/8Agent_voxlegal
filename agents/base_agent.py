"""
Base Agent — All 8 VoxLegal agents inherit from this.

Provides:
- Shared access to the Ollama LLM
- A consistent process() interface
- Confidence scoring
- Structured output parsing
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """Abstract base class for all VoxLegal agents."""

    name: str = "BaseAgent"
    description: str = "Base agent"

    def __init__(self, llm, verbose: bool = False):
        self.llm = llm
        self.verbose = verbose

    # ── Public API ──────────────────────────────────────────────

    @abstractmethod
    def process(self, state: dict) -> dict:
        """
        Process the current pipeline state and return an enriched state.

        Every agent receives the full state dict and adds its own keys.
        The orchestrator passes state from agent to agent.
        """
        ...

    # ── Helpers ─────────────────────────────────────────────────

    def _call_llm(self, prompt: str) -> str:
        """Call the shared Ollama LLM with a prompt string."""
        if self.verbose:
            print(f"[{self.name}] Calling LLM ...")
        response = self.llm.invoke(prompt)
        if self.verbose:
            print(f"[{self.name}] LLM responded ({len(response)} chars)")
        return response.strip()

    def _stream_llm(self, prompt: str):
        """Stream tokens from the shared Ollama LLM."""
        if self.verbose:
            print(f"[{self.name}] Streaming LLM ...")
        for chunk in self.llm.stream(prompt):
            yield chunk

    def _parse_json_from_response(self, text: str) -> dict | None:
        """
        Attempt to extract a JSON object from an LLM response.

        Handles cases where the model wraps JSON in markdown code fences
        or includes extra commentary.
        """
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code fences
        patterns = [
            r"```json\s*\n(.*?)\n\s*```",
            r"```\s*\n(.*?)\n\s*```",
            r"\{.*\}",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    candidate = match.group(1) if match.lastindex else match.group(0)
                    return json.loads(candidate)
                except (json.JSONDecodeError, IndexError):
                    continue

        return None

    def _clamp_confidence(self, value: Any) -> float:
        """Ensure confidence is a float between 0.0 and 1.0."""
        try:
            v = float(value)
            return max(0.0, min(1.0, v))
        except (TypeError, ValueError):
            return 0.5
