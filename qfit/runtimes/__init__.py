"""Runtime observation providers (ollama, llama.cpp, future runtimes)."""

from .types import RuntimeInstance, ProviderReport, RuntimeProvider
from .registry import RuntimeRegistry
from .ollama import OllamaRuntimeProvider
from .llamacpp import LlamaCppProvider

__all__ = [
    "RuntimeInstance", "ProviderReport", "RuntimeProvider",
    "RuntimeRegistry", "OllamaRuntimeProvider", "LlamaCppProvider",
]
