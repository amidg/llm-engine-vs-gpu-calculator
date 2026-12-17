# v100-calc

V100 inference speed/RAM/$ calculator. Flat-design UI, FastAPI backend, SQLite store.

    ./restart.sh          # build + replace container (removes the old one)
    # http://127.0.0.1:8090

## What it does
- Pick model (Qwen3.8-Flash-Next / Hy4-Flash / DeepSeek-V4.1-Flash / Qwen4-35B-A3B),
  V100 config (2x/4x, PCIe/SXM2, 16/32 GB), engine (1Cat-vLLM / Lapilli / Strata-V100 / Maya),
  quant, users, GPU price.
- Shows decode t/s per user + aggregate, interpolation status (measured / interpolated /
  extrapolated / estimate / structural-X), host RAM GB at N users, context, max users,
  t/s per $1,000, $ per user at ≥50 t/s.
- Physics validation (physics.py): single allocation_plan drives hard gates + engine-specific
  memory pools + bandwidth ceiling. Placement = llama.cpp convention (KV first, experts fill
  VRAM, RAM tier, NVMe spill for mmap engines; 1Cat is VRAM-only). RAM line items are
  engine-documented (Lapilli ram-reserve-mib 16/10/20, Strata arena48+conv-cache12+keep8,
  Maya headroom12). Bars per pool (GPU1..4, System RAM, NVMe) with stacked color segments.
- KV cache is DERIVED from HF config.json (kvcalc.py): full-attn layer count x KV heads x
  head_dim, MLA (kv_lora_rank+rope) + sliding-window caps + GDN per-stream state, llama.cpp
  pad256, q8_0/q4_0 cache dtypes. Shown verbatim in the UI.
- n-gram/PLE table sizes: HF metadata only (index.json + 2MB safetensors header Range reads,
  hf_tables.py; GGUF files are never parsed). UI selector: pack-compressed vs HF dtype
  variants (BF16 default). System RAM and NVMe capacity are inputs; SXM2 configs add a
  carrier-board+cooling cost field feeding t/s/$ and $/user.
- HF button: live model-card lookup (arch, params, context, GGUF quant files, KV derivation,
  HF table scan).
- Sync button: POST /api/sync refetches engine READMEs, extracts V100 benchmark rows with
  an LLM (deepseek-v4.1-flash → hy4-flash fallback, OpenCode Go), upserts into SQLite.
  The UI reads the DB at runtime; synced rows persist across restarts.

## Endpoints
    GET  /api/state        model/engine/config/quant + anchors (built from DB + static gates)
    POST /api/calc         {model,engine,config,quant,users,gpu_price} -> metrics
    POST /api/sync         README -> LLM -> SQLite
    GET  /api/rows         raw DB rows
    GET  /api/model-card?repo=Qwen/Qwen4-35B-A3B

## Files
    app.py        API + interpolation (log-log between published anchors, alpha shown)
    db.py         SQLite (data/benchmarks.db); seeded from data/benchmarks.json on first boot
    data/         curated gates JSON (structural-X rules, RAM/VRAM metadata) + DB (volume-mounted)
    static/       frontend (flat design; spec: designmd.app/library/flat-design)
    .env          OPENCODE_GO_API_KEY, SYNC_BASE_URL, SYNC_MODEL, SYNC_FALLBACK_MODEL (chmod 600)

## Notes
- Rootless default network + `-p 8090:8090` (pasta). Reach it at `http://127.0.0.1:8090` —
  use 127.0.0.1, not `localhost` (pasta forwards IPv4 only; `localhost` tries ::1 first).
  Full image refs required (rootless short-name mode).
- Structural-X rules (e.g. 1Cat TP shards > 16/32 GB per card) live in data/benchmarks.json.
- LLM-extracted rows land with origin=llm, curated seeds origin=seed; verify a synced number
  against its stored quote before trusting it. Never promote on a single scraped row.
- Dev without container: pip install -r requirements.txt && uvicorn app:app --port 8090

## Sources (estimation model)
- alvarobartt/hf-mem — metadata-only Range reads: weights + KV + engine overhead
- GinckL/vram-fit — ggml block sizes; llama.cpp KV alloc: pad256(ctx), sliding
  min(ctx, window+512), q8_0=34/32, q4_0=18/32
- FlyTOmeLight/llm-cal — provenance labeling, MLA KV = kv_lora_rank+rope, TP KV sharding
- ggml-org/llama.cpp discussions #32787 (memory_budget.py VRAM/RAM/DISK residency) and
  #31332 (llm-vram-calculator)
- gdevenyi/huggingface-estimate — activation buffers, per-layer speed-of-light
- ulissesflores/llm-memory-meter — layer_types cache model (full/sliding/linear)
- JimJafar/llm-calc — HF on-disk bytes, GQA/MQA KV, layer-level offload guidance
- Engine constants: ai/compose.yml (ARENA_PIN, conversation-cache-mib, RAM_KEEP),
  Lapilli README serve flags, Maya README, 1Cat-vLLM RELEASE.md

