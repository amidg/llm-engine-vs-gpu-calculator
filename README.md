# v100-calc

LLM inference speed/RAM/$ calculator for NVIDIA and AMD GPUs (V100 presets + any GPU via
TechPowerUp/Wikipedia LLM lookup). Flat-design UI, FastAPI backend, SQLite store.

Four stages, top to bottom:
1. Model & requirements — default-model dropdown (Qwen3.8-Flash-Next, Qwen4-35B-A3B,
   DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-Flash) plus a text field for curated keys / HF repos;
   n-gram table,
   users (text field, any count), context, minimum decode t/s. No engine/quant choice
   here: the model card is independent of engines.
2. Host system — CPU cores, RAM, NVMe inputs (no presets); per-engine core note.
3. GPUs — add GPU entries with the + button (model / cards / format / price, ×
   removes; SXM/OAM rows expose an editable carrier+cooling cost). The GPU model
   box is the search box: type any NVIDIA/AMD card and a TechPowerUp-via-LLM
   lookup auto-fires (⟳ per row re-triggers); paste-TechPowerUp-text is the
   fallback for TPU's headless bot-wall. Each entry renders its own result card:
   decode t/s per user is ALWAYS shown, labeled verified (measured / interpolated
   from published anchors) or estimated (physics bandwidth ceiling, no published
   build for that shape), colored against the target (green ≥target, amber ≥70%,
   orange ≥40%, red below), plus aggregate, host RAM, $/user, t/s per $1k,
   segmented memory-pool bars, engine feasibility matrix, checks & assumptions.
4. Result — /api/result-matrix: per GPU entry, every available quant × every engine
   with expected t/s (verified from published anchors or estimated from physics),
   placement and support note; click a row to select that quant/engine for the
   entry's detailed result.

    ./restart.sh          # build + replace container (removes the old one)
    # http://127.0.0.1:8090

## What it does
- Pick model (Qwen3.8-Flash-Next / Hy4-Flash / DeepSeek-V4.1-Flash / Qwen4-35B-A3B),
  GPU model (28 presets: V100 default, P100, RTX 3060-5090, A100/A30/A40/L40S, H100/H200,
  B200, RX 7800XT-9070XT, MI50-MI300X — or type any NVIDIA/AMD card and press Lookup /
  paste TechPowerUp page text; specs extracted by the same OpenCode LLM backend as
  README sync, quote-verified, cached in data/gpus.json), then number of cards and
  format. Format is data-driven: PCIe is the default; SXM2/3/4/5/6 (NVIDIA generations,
  not cross-compatible) and OAM (AMD) are offered only for GPUs that ship in them —
  P100/V100/V100S PCIe+SXM2, A100/A800 PCIe+SXM4, H100 PCIe+SXM5, H200 SXM5,
  B200/B300 SXM6-only, MI210/MI100/MI50 PCIe-only, MI250X/MI300X OAM-only,
  all consumer GeForce/Radeon PCIe-only.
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
    GET  /api/state        model/engine/config/quant + anchors + gpus + systems + cpu_req
    POST /api/calc         {model,engine,config,quant,users,gpu_price,ram_gb,nvme_gb,gpu_name} -> metrics
    POST /api/recommend    {model,engine,quant,users,ctx_k,min_tps,ram_gb,nvme_gb} -> ranked GPU options
    POST /api/sync         README -> LLM -> SQLite
    GET  /api/rows         raw DB rows
    GET  /api/model-card?repo=Qwen/Qwen4-35B-A3B
    POST /api/gpu-lookup   {name} -> TechPowerUp slug search -> page -> LLM extract -> data/gpus.json
    POST /api/gpu-text     {name,text,source} -> LLM extract from pasted spec page text (TPU path
                           when the site's JS bot-wall blocks headless fetches)
    GET  /api/gpus         cached GPU specs

## Files
    app.py        API + interpolation (log-log between published anchors, alpha shown)
    physics.py    allocation plans, hard gates, bandwidth ceiling, engine feasibility overlay
    kvcalc.py     KV bytes/token derived from HF config.json (not a dict)
    hf_tables.py  HF safetensors metadata scanner for n-gram/PLE table sizes (Range reads only)
    gpu_specs.py  TechPowerUp-first GPU spec retrieval + quote-required LLM extraction
    db.py         SQLite (data/benchmarks.db); seeded from data/benchmarks.json on first boot
    data/         curated gates JSON + DB + gpus.json + tables.json (volume-mounted)
    static/       frontend (flat design; spec: designmd.app/library/flat-design)
    .env          OPENCODE_GO_API_KEY, SYNC_BASE_URL, SYNC_MODEL, SYNC_FALLBACK_MODEL (chmod 600)

## Notes
- Rootless default network + `-p 8090:8090` (pasta). Reach it at `http://127.0.0.1:8090` —
  use 127.0.0.1, not `localhost` (pasta forwards IPv4 only; `localhost` tries ::1 first).
  Full image refs required (rootless short-name mode).
- Structural-X rules (e.g. 1Cat TP shards > 16/32 GB per card) live in data/benchmarks.json.
- GPU specs: TechPowerUp serves a JS bot-wall (403) to plain HTTP and to datacenter IPs,
  so /api/gpu-lookup resolves the TPU slug via DDG (Jina reader proxy when the local IP
  is blocked), falls through videocardz/Wikipedia spec tables (also via Jina), and
  /api/gpu-text takes pasted TechPowerUp page text. All extractions require a verbatim
  quote and are cached in data/gpus.json. Non-V100 GPUs: engines without published builds
  (1CatRT, Lapilli) are marked X; bandwidth/link ceilings use the retrieved specs.
- Form factors per GPU (formats field in data/gpus.json; LLM prompt demands them only
  when the page states the module variant). Physics models the host uplink per SXM
  generation (SXM2=PCIe3-class 26 GB/s, SXM4=55, SXM5/6=105; OAM=host PCIe gen), and
  the SXM/OAM carrier+cooling cost field appears only for module formats.
  Research basis: gpuresource.com/nvidia-datacenter-gpu-lineage (per-SKU form factors),
  en.wikipedia.org/wiki/SXM_(socket) (SXM generations, DGX/HGX baseboards),
  amd.com MI300X specs ("GPU Form Factor OAM Module", MI210 = PCIe),
  AMD MI200 sales playbook (MI250/X = OAM, MI210 = PCIe).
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
  Lapilli README serve flags, Maya README, 1CatRT RELEASE.md
- 1CatAI/1Cat-vLLM discussion #650 — NVLink vs no-NVLink TP2 A/B: decode 125.22 vs
  38.60 t/s (3.24x), prefill 2903 vs 1207 t/s (2.41x); 4x V100 PCIe TP4 achieved
  59-70% of published NVLink numbers; NCCL_P2P_LEVEL=SYS worth +36-49% prefill
- squibloads/vllm-pcie-allreduce — same model/config (Qwen3.8-Flash-Next NVFP4,
  262K): 4x V100 2+2 NVLink/PCIe 75.9 t/s NCCL / 91.5 patched vs 4x all-NVLink
  76.7 / 93.5 @6K; measured all-reduce 44.8 us @128 KiB on PCIe
- andrewleech/v100-llm-kit — NVLink P2P copy ~33 GB/s vs ~8-13 GB/s over PCIe x8;
  NCCL+NVLink +17-21% aggregate / +45-66% prefill vs no P2P under concurrency

