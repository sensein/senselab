"""Settings of the fake vLLM server."""

from typing import Any

SETTINGS: dict[str, Any] = {
    "max_model_len": 4096,
    "max_num_seqs": 4,
    "dtype": "bfloat16",
    "device_memory_bytes": 40 * 2**30,
    "unbudgeted_bytes": 2 * 2**30,
    "kv_cache_dtype": "auto",
    "generation_config": "vllm",
    "limit_mm_per_prompt": {"image": 0},
    "enable_prefix_caching": False,
    "flashinfer_sampler": False,
}
