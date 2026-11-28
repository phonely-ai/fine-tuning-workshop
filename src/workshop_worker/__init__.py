"""workshop_worker: the GPU worker agent and LoRA trainer that run on every GPU machine.

Modules:
- `agent`: the `workshop-worker` process (register, heartbeat, claim jobs, load adapters).
- `train`: `python -m workshop_worker.train`, one LoRA training run in its own process.
- `data`: training-data validation, recipe defaults and caps, chat-template rendering.
- `adapters`: the on-disk adapter cache (download, safe unpack, LRU cleanup).
- `api`, `vllm`: small HTTP clients for the coordinator API and the local vLLM server.
- `gpu`: GPU name and memory through NVML or nvidia-smi.
"""
