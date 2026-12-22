"""SpecDecode: an LLM inference engine with paged KV, prefix caching and speculative decoding."""

from .engine import LLM, SamplingParams

__all__ = ["LLM", "SamplingParams"]
__version__ = "0.1.0"
