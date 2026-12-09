# LoRA metadata preparation on CUDA

**Relation to open PRs.** [#53309](https://github.com/vllm-project/vllm/pull/53309) groups tokens on the CPU using buckets or a stable sort, and [#64764](https://github.com/vllm-project/vllm/pull/64764) (draft) uses NumPy and uploads the sorted indices along with the other metadata. Both move the per-token sort to the host. This PR leaves the sort on the GPU, so the host only counts slots and the extra upload is the slot ID, count and offset for each distinct slot rather than an index per token. The trade-off is that one GPU sort per mapping remains on the stream. 

**Mapping contract.** Both inputs must describe the same physical slot at each token position. The GPU wrapper obtains both from the same resolved slot list. The assertion catches a truncated or oversized list. Checking equal-length values against the device would reintroduce a readback on the hot path.

**Backend coverage.** `PunicaWrapperXPU` already inspects host token mappings to select its single-adapter GEMM path. Its general metadata calls still use the tensor-only interface. I kept the dedicated XPU path separate because I had no XPU hardware to test a shared implementation. ROCm and the XPU Triton configuration also select `PunicaWrapperGPU`. Local validation covered NVIDIA CUDA.

### Correctness tests

Tested commit `a8198362987c6ae4ae9acc5e6fb365951f51d10f` on one NVIDIA H20 with CPython 3.13.16.

```bash
python -m pytest --import-mode=importlib -q -o addopts= \
  tests/lora/test_punica_ops.py::test_prepare_tensors_rejects_mismatched_host_mapping_length \
  tests/lora/test_punica_ops.py::test_update_lora_metadata_without_device_readback
```

```text
4 passed, 1 warning in 1.03s
```

The warning is PyTorch's notice that synchronization debug mode detects only a subset of synchronizing operations. Local pre-commit checks passed on the full diff, including Ruff lint, Ruff format and mypy.

### Serving setup

Baseline `aa151b40925e42a20c79475660c3d84555687af9`, benchmarked candidate `4289890cf871a6aa2c26ca729e280425a9826b64`. The benchmarked candidate and the PR head after sign-off (`a819836`) have the same Git tree (`3c704a2926ba8f3b9945c87698153a46aa8d6a0d`). Both benchmark arms used the compiled extensions from the same vLLM 0.35.0rc1.dev387+gaa151b409 wheel, PyTorch 2.14.0+cu130 (CUDA 13.0), one NVIDIA H20 and Qwen3.5-35B-A3B (snapshot `b1fc3d59ae0ab1e4279e04a8dd0fc4dc361fc2b6`). All benchmark processes ran on CPython 3.13.16.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL" \
  --served-model-name "$MODEL" "$MODEL_ALIAS" --host 127.0.0.1 --port 7777 \
  --enable-lora --lora-modules "${ADAPTERS[@]}" --max-loras 10 --max-lora-rank 16 \
  --specialize-active-lora --enable-tower-connector-lora --async-scheduling \
  --tensor-parallel-size 1 --max-num-seqs 40 --max-num-batched-tokens 8192 \
  --max-model-len 20000 --gpu-memory-utilization 0.98 --enable-prefix-caching \
  --mm-processor-cache-gb 5 --limit-mm-per-prompt '{"image":18,"video":0}' \
  --reasoning-parser qwen3 --trust-remote-code
```

**Workload shape.** The 2,000 timed requests each contained one image and averaged 1,125.23 prompt tokens. The server registered 17 LoRA adapters at startup. The replay used nine of them across 1,998 requests. The other two requests used the base model without LoRA. Generation averaged 3.53 tokens per request across all runs, so most tokens were prompt tokens. The input corpus is private.

Each run started a fresh service and replayed the same workload through the four-worker `/predict` endpoint. After 32 warm-up requests and an engine drain, the client sent 2,000 timed requests. Each slot reopened as soon as a worker received a full nonstreaming response from vLLM. We timed the run from the first HTTP request headers sent to the last complete application response.

The commands below use the private replay harness and local path placeholders, so they document the method rather than provide a public reproduction. Both the application and the load client used the same environment. We set `CONCURRENCY` to 8, 16, 32 or 40 for each run.

```bash
export C40_CONCURRENCY="$CONCURRENCY" C40_WORKLOAD="$CORPUS_DIR"
export C40_SIGNAL_SOCKET="$SOCKET_DIR/completion.sock" C40_LATENCY_TOOLS="$TOOLS_DIR"
export C40_POLL_SECONDS=0.25

python -m uvicorn controlled_front:server --host 127.0.0.1 --port 18791 --workers 4
# In a second shell with the same settings, once the application is ready:
python "$DRIVER_DIR/closed_client.py" "$RUN_DIR" "$HISTORY_DIR"
```

### Paired wall times

Seconds from the first request headers sent to the last complete response for each 2,000-request run. Each cell gives baseline / candidate.

| Outstanding calls | Pair 1 (s) | Pair 2 (s) | Pair 3 (s) |
| ---: | ---: | ---: | ---: |
| 8 | 236.501 / 227.257 | 236.794 / 229.885 | 234.270 / 228.868 |
| 16 | 207.092 / 201.468 | 207.564 / 200.248 | 207.982 / 201.853 |
| 32 | 191.518 / 187.626 | 190.744 / 186.847 | 190.884 / 186.972 |
| 40 | 189.164 / 185.155 | 189.425 / 185.511 | 189.259 / 185.415 |
