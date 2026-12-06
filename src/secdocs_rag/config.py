"""Settings read from environment variables, with defaults for a local Ollama setup.

Every setting can be overridden with an environment variable prefixed 'SECDOCS_',
for example 'SECDOCS_LLM_MODEL=llama3.1:8b'.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

def _env(name: str, default: str) -> str:
    return os.environ.get(f"SECDOCS_{name}", default)


@dataclass(frozen=True)
class Settings:
    # Which backend answers questions: "ollama" local or "openai" (any OpenAI-compatible API).
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b-instruct"
    # Which backend turns text into vectors. Same two options
    embed_provider: str = "ollama"
    embed_model: str = "nomic-embed-text"

    ollama_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""

    data_dir: Path = Path("data")
    request_timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_provider=_env("LLM_PROVIDER", cls.llm_provider),
            llm_model=_env("LLM_MODEL", cls.llm_model),
            embed_provider=_env("EMBED_PROVIDER", cls.embed_provider),
            embed_model=_env("EMBED_MODEL", cls.embed_model),
            ollama_url=_env("OLLAMA_URL", cls.ollama_url),
            openai_base_url=_env("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env("OPENAI_API_KEY", cls.openai_api_key),
            data_dir=Path(_env("DATA_DIR", str(cls.data_dir))),
            request_timeout=float(_env("REQUEST_TIMEOUT", str(cls.request_timeout)))
        )

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    def index_dir(self, chunk_size: int) -> Path:
        return self.data_dir / "index" / f"chunks_{chunk_size}"