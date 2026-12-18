"""Physical feasibility + engine-specific memory pools for V100 inference.

Placement model follows llama.cpp / vram-fit conventions: KV and non-expert
weights get VRAM first, experts fill the rest, overflow goes to the RAM tier,
and engines with mmap expert streaming (Lapilli --mmap-experts, Maya, Strata
pinned arena + SSD packs) can spill the tier to NVMe. 1CatRT cannot: the
model + KV pool must live in VRAM.

RAM line items are engine-documented, not mush:
  Lapilli: --ram-reserve-mib from the published serve configs
           (Flash-Next 16 GiB, Hy4 10 GiB, Coder 20 GiB)
  Strata:  pinned arena <= 48 GiB invariant + conversation-cache 12 GiB
           + STRATA_RAM_KEEP_GIB 8 (ai/compose.yml)
  Maya:    n-gram streaming headroom ~12 GiB
  1Cat:    PLE table + OS
Per-token KV bytes derive from HF config.json via kvcalc (llama.cpp pad256
and q8_0/q4_0 cache types). n-gram/PLE table sizes are exact HF on-disk bytes
via hf_tables (safetensors index + Range header reads); pack-compressed sizes
stay as curated options. Bandwidth ceiling is conservative; values up to 3x
it are 'within model uncertainty', beyond that = physically impossible.
Assumptions (labeled in output): HBM 900 GB/s/card x 0.6 effective; PCIe Gen3
x16 ~26 GB/s/dir/card; SXM2 carrier: shared x16 uplink ~26 GB/s total;
NVMe 5 GB/s; MTP x4; expert-cache hit 0.8.
"""

import re

import kvcalc

HBM = 900.0
HBM_EFF = 0.6
PCIE_GBPS = 26.0
SXM2_UPLINK_GBPS = 26.0        # 4 modules share one x16 bridge on the carrier
NVME_GBPS = 5.0
MTP = 4.0
CACHE_HIT = 0.8
RESERVE_GB = 1.5               # per card
TOLERANCE = 3.0
SPILL_ENGINES = {"Lapilli", "Maya", "Strata-V100"}

ACTIVE_B = {"Qwen4-35B-A3B": 3.3, "Qwen3.8-Flash-Next": 6.1,
            "Hy4-Flash": 12.0, "DeepSeek-V4.1-Flash": 17.0, "GLM-5.3-Flash": 18.0}
# Curated set: published pack facts per (model, quant). KV bytes/token are NOT
# here - they derive from HF config.json via kvcalc. "table" is the
# pack-compressed n-gram/PLE size; HF-official sizes are scanned at runtime
# by hf_tables and offered as variants. ram_reserve = documented engine flag.
LAYOUT = {
 "Qwen4-35B-A3B": {
   "NVFP4":                 {"pack": 45.4, "w": 34.8, "table": 10.6, "shards": 1, "ram_reserve": 16},
   "official pack":         {"pack": 45.4, "w": 45.4, "table": 0, "shards": 1, "ram_reserve": 16},
   "official pack (or GPTQ)":{"pack": 45.4, "w": 45.4, "table": 0, "shards": 1, "ram_reserve": 16},
   "UD-IQ1_S":              {"pack": 24, "w": 16, "table": 8, "shards": 1, "ram_reserve": 16},
   "UD-Q4_K_XL":            {"pack": 116.6, "w": 92.6, "table": 24, "shards": 1, "ram_reserve": 16},
   "FITQ 4.0bpw":           {"pack": 30.2, "w": 19.6, "table": 10.6, "shards": 1, "ram_reserve": 16},
   "FITQ/1_S":              {"pack": 30.2, "w": 19.6, "table": 10.6, "shards": 1, "ram_reserve": 16},
   "GSQ-RCO IQ3_S":         {"pack": 34, "w": 28, "table": 6, "shards": 1, "ram_reserve": 16}},
 "Qwen3.8-Flash-Next": {
   "NVFP4":                 {"pack": 70, "w": 70, "table": 0, "shards": 1, "ram_reserve": 16},
   "UD-Q4_K_XL":            {"pack": 115, "w": 95, "table": 20, "shards": 1, "ram_reserve": 16},
   "Q4_K_XL":               {"pack": 115, "w": 95, "table": 20, "shards": 1, "ram_reserve": 16},
   "UD-IQ3_XXS":            {"pack": 87.6, "w": 72.6, "table": 15, "shards": 1, "ram_reserve": 16},
   "Swift IQ3_S":           {"pack": 75, "w": 48, "table": 27, "shards": 6, "ram_reserve": 0},
   "cyber-frost":           {"pack": 112.5, "w": 100.5, "table": 12, "shards": 1, "ram_reserve": 12}},
 "Hy4-Flash": {
   "NVFP4":                 {"pack": 159, "w": 96.6, "table": 63.4, "shards": 1, "ram_reserve": 10},
   "Maya-XS":               {"pack": 44.8, "w": 44.8, "table": 63.4, "shards": 1, "ram_reserve": 12}},
 "GLM-5.3-Flash": {  # Unsloth published GGUF file sizes (GB); 320B MoE, 18B active
   "UD-IQ1_S":          {"pack": 93.1, "w": 90.6, "table": 0, "shards": 3, "ram_reserve": 16},
   "UD-IQ2_XXS":        {"pack": 101.8, "w": 99.0, "table": 0, "shards": 4, "ram_reserve": 16},
   "UD-IQ3_XXS":        {"pack": 120.4, "w": 117.5, "table": 0, "shards": 4, "ram_reserve": 16},
   "UD-Q3_K_XL":        {"pack": 147.5, "w": 144.0, "table": 0, "shards": 4, "ram_reserve": 16},
   "UD-Q4_K_XL":        {"pack": 199.7, "w": 196.0, "table": 0, "shards": 6, "ram_reserve": 16},
   "BF16":              {"pack": 641.6, "w": 630.0, "table": 0, "shards": 14, "ram_reserve": 16}},
 "DeepSeek-V4.1-Flash": {
   "IQ2_XXS":               {"pack": 192, "w": 80, "table": 110.6, "shards": 1, "ram_reserve": 20},
   "1214-XS":               {"pack": 283, "w": 220, "table": 63, "shards": 6, "ram_reserve": 12},
   "1017-S":                {"pack": 340, "w": 277, "table": 63, "shards": 6, "ram_reserve": 12}},
}
# offline fallback for KV only (live path derives from config.json)
KV_GB_262K_FP16 = {"Qwen4-35B-A3B": 5.0, "Qwen3.8-Flash-Next": 6.0,
                   "Hy4-Flash": 3.4, "DeepSeek-V4.1-Flash": 12.1, "GLM-5.3-Flash": 6.4}
KV_BITS = {("Qwen4-35B-A3B", "1CatRT"): 8, ("Qwen4-35B-A3B", "Lapilli"): 8,
           ("Qwen4-35B-A3B", "Maya"): 8, ("Qwen4-35B-A3B", "Strata-V100"): 8,
           ("Hy4-Flash", "Maya"): 8, ("Qwen3.8-Flash-Next", "Strata-V100"): 8,
           # official Lapilli serve config for Flash-Next: kv int8 (fp16 KV is Coder/Hy4 only)
           ("Qwen3.8-Flash-Next", "Lapilli"): 8,
           ("Qwen3.8-Flash-Next", "1CatRT"): 16}
POOL_TOKENS = {("Qwen4-35B-A3B", "1CatRT", 4): 1_650_000}
BITS = [("nvfp4", 0.53), ("q4_k", 0.60), ("iq4", 0.55), ("fitq", 0.50),
        ("iq3", 0.43), ("q3_k", 0.44), ("iq2", 0.31), ("q2_", 0.31),
        ("iq1", 0.22), ("fp8", 1.0), ("q8", 1.0), ("swift", 0.42)]

def quant_bits(q):
    q = (q or "").lower()
    for pat, b in BITS:
        if pat in q:
            return b
    return 0.5

def kv_gb_user(model, ctx_k, kv_bits, arch=None):
    """Returns (GB per user, derivation formula). Derived from config.json
    when arch is present; falls back to the measured-anchor table offline."""
    if arch:
        gb, formula = kvcalc.kv_gb_per_stream(arch, ctx_k, kv_bits)
        if gb:
            return gb, formula
    base = KV_GB_262K_FP16.get(model, 6.0)
    bpe = {16: 1.0, 8: 0.5, 5: 0.34, 4: 0.28}.get(int(kv_bits), 1.0)
    f = (ctx_k or 262) / 262.0
    return base * f * bpe, f"fallback anchor {base} GB fp16 @262K (no config)"

def _act_gb(cfg_arch):
    """Per-card activations + graphs: llama.cpp compute-buffer approximation
    (ubatch x hidden x fp16 x 3 buffers) + ~0.8 GB CUDA graphs/runtime (hf-mem)."""
    t = kvcalc.text_cfg(cfg_arch or {})
    hidden = t.get("hidden_size") or 4096
    return round(0.8 + 512 * hidden * 2 * 3 / 1e9, 2)

def allocation_plan(model, engine, config, quant, users, kvu, w,
                    ram_in_gb=96, nvme_in_gb=1024, layout=None, table=None,
                    gpu=None):
    """One source of truth for gates, pools and bandwidth.
    table = {"gb":, "shards":, "src":} HF variant override, else pack size."""
    cards = int(config.split("x")[0])
    gbm = int(config.split()[-1])
    vram = cards * gbm
    lay = layout or LAYOUT.get(model, {}).get(quant, {})
    tables = (table or {}).get("gb", lay.get("table", 0))
    tsrc = (table or {}).get("src", "pack")
    tshards = (table or {}).get("shards", lay.get("shards", 1))
    kv_total = kvu * users
    kv_pool = vram - RESERVE_GB * cards
    reserve = lay.get("ram_reserve", 16)
    act = _act_gb(None)
    if engine == "1CatRT" and model == "Qwen4-35B-A3B" and quant == "NVFP4":
        w = 18.1
    if engine == "1CatRT":
        # no expert offload: everything on the cards
        resident_w = min(w, max(kv_pool - kv_total, 0))
        tier = 0.0
        spill = 0.0
    elif engine == "Strata-V100":
        # KV on cards; experts: hot on cards, pinned arena in RAM, cold on SSD
        resident_w = min(w, max(kv_pool - kv_total, 0))
        arena = min(48.0, max(0.0, ram_in_gb - 20.0))    # conv 12 + keep 8
        tier = min(max(0.0, w - resident_w), arena)
        spill = max(0.0, w - resident_w - arena)
    else:                                                # Lapilli / Maya
        resident_w = min(w, max(kv_pool - kv_total, 0))
        avail = max(0.0, ram_in_gb - reserve - 4.0)      # reserve + OS
        tier = min(max(0.0, w - resident_w), avail)
        spill = max(0.0, w - resident_w) - tier
    return dict(cards=cards, gbm=gbm, vram=vram, kv_total=kv_total, kv_pool=kv_pool,
                reserve=reserve, act=act, w=w, resident_w=resident_w, tier=tier,
                spill=max(0.0, spill), arena=min(48.0, max(0.0, ram_in_gb - 20.0)),
                tables=tables, tsrc=tsrc, tshards=tshards)

def build_pools(model, engine, config, quant, users, kvu, plan,
                ram_in_gb=96, nvme_in_gb=1024):
    """Engine-specific allocation -> pools with stacked color segments."""
    cards, gbm = plan["cards"], plan["gbm"]
    w, kv_total = plan["w"], plan["kv_total"]
    act = plan["act"]
    seg = lambda label, gb, cls: {"label": label, "gb": round(gb, 2), "cls": cls}
    pools = []
    if engine == "1CatRT":
        kv_host = 0.4 * users if model == "Qwen3.8-Flash-Next" else 0
        kv_cards = max(0.0, kv_total - kv_host)
        for i in range(cards):
            pools.append({"name": f"GPU {i+1}", "max": gbm, "segments": [
                seg("weights", w / cards, "w"), seg("KV", kv_cards / cards, "kv"),
                seg("MTP/graph", 2.0, "mtp"), seg("act", act, "act")]})
        ple_ram = min(plan["tables"], 16.0)
        pools.append({"name": "System RAM", "max": ram_in_gb, "segments":
            [seg("PLE", ple_ram, "ple"), seg("OS", 4.0, "os")] +
            ([seg("KV history", kv_host, "kv")] if kv_host else [])})
        if plan["tables"] - ple_ram > 0:
            pools.append({"name": "NVMe (streamed)", "max": nvme_in_gb,
                          "segments": [seg("PLE overflow", plan["tables"] - ple_ram, "table")]})
    elif engine == "Strata-V100":
        arena = min(48.0, w + kv_total)
        hot = min(w, 48.0) * 0.10 + 8.0 / cards
        for i in range(cards):
            pools.append({"name": f"GPU {i+1}", "max": gbm, "segments": [
                seg("trunk/hot", hot, "w"), seg("KV", kv_total / cards, "kv"),
                seg("act", act, "act")]})
        pools.append({"name": "System RAM", "max": max(ram_in_gb, arena + 20),
                      "segments": [seg("pinned arena", arena, "tier"),
                                   seg("conv cache", 12.0, "res"),
                                   seg("RAM keep", 8.0, "os")]})
        pools.append({"name": "NVMe (mmap)", "max": nvme_in_gb, "segments":
                      [seg("cold experts", max(0.0, w - min(w, arena + plan["resident_w"])), "spill"),
                       seg(f"table {plan['tsrc']}", plan["tables"], "table")]})
    else:  # Lapilli / Maya: KV first, weights fill free VRAM, RAM tier, NVMe spill
        for i in range(cards):
            pools.append({"name": f"GPU {i+1}", "max": gbm, "segments": [
                seg("weights", plan["resident_w"] / cards, "w"),
                seg("KV", kv_total / cards, "kv"), seg("act", act, "act")]})
        pools.append({"name": "System RAM", "max": ram_in_gb, "segments": [
            seg("experts (RAM tier)", plan["tier"], "tier"),
            seg("ram-reserve", plan["reserve"], "res"), seg("OS", 4.0, "os")]})
        pools.append({"name": "NVMe (streamed)", "max": nvme_in_gb, "segments": [
            seg(f"table {plan['tsrc']} x{plan['tshards']}", plan["tables"], "table"),
            seg("expert spill", plan["spill"], "spill")]})
    for p in pools:
        p["used"] = round(sum(s["gb"] for s in p["segments"]), 1)
        p["pct"] = min(999, round(100.0 * p["used"] / p["max"]))
        p["parts"] = " + ".join(f"{s['label']} {s['gb']}" for s in p["segments"]
                                if s["gb"] > 0.01)
    return pools

def check(model, engine, config, quant, users, kv_bits=None,
          ctx_k=262, ram_base_gb=0, ram_in_gb=96, nvme_in_gb=1024,
          arch=None, table=None, gpu=None):
    """gpu = {mem_bw_gbps, bus} from data/gpus.json (TechPowerUp LLM lookup);
    None keeps the V100 defaults (HBM2 900 GB/s, PCIe Gen3)."""
    sxm = re.search(r"SXM(\d)", config)
    oam = "OAM" in config
    nvlink = "NVLink" in config
    fmt = ("SXM" + sxm.group(1)) if sxm else ("OAM" if oam else ("NVLink" if nvlink else "PCIe"))
    bw = (gpu or {}).get("mem_bw_gbps") or HBM
    bus = (gpu or {}).get("bus") or "PCIe 3.0"
    gen = {"3": PCIE_GBPS, "4": 55.0, "5": 105.0}.get(
        (re.search(r"PCIe\s*(\d)", bus).group(1) if re.search(r"PCIe\s*(\d)", bus) else "3"),
        PCIE_GBPS)
    # SXM host uplink scales with the PCIe gen carried on the baseboard:
    # SXM2 (Pascal/Volta) = PCIe3-class, SXM4 (Ampere) = PCIe4, SXM5/6 = PCIe5;
    # OAM host bus = PCIe 4/5 x16 (AMD), Infinity Fabric side is the NVLink analog.
    uplink = {"2": PCIE_GBPS, "3": 30.0, "4": 55.0, "5": 105.0, "6": 105.0}.get(
        sxm.group(1) if sxm else "", max(gen, PCIE_GBPS))
    lay = LAYOUT.get(model, {}).get(quant, {})
    pack_gb, weights_gb = lay.get("pack"), lay.get("w")
    kv_bits = kv_bits or KV_BITS.get((model, engine), 16)
    ram_base_gb = max(ram_base_gb, ram_in_gb)
    out = {"assumptions": (f"HBM {bw:g}x{HBM_EFF}/card, link {'{} shared uplink {:.0f} GB/s'.format(fmt, uplink) if (sxm or oam) else ('NVLink x2' if nvlink else bus)}, "
                           f"MTP x{MTP:g}, cache hit {CACHE_HIT}; KV llama.cpp pad256; "
                           f"table bytes: HF header scan"),
           "fails": [], "warns": [], "ok": []}

    kvu, kv_formula = kv_gb_user(model, min(ctx_k or 262, 1024), kv_bits, arch=arch)
    out["kv_derivation"] = kv_formula
    w = weights_gb or pack_gb
    plan = allocation_plan(model, engine, config, quant, users, kvu, w or 0,
                           ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb,
                           layout=lay, table=table)
    cards, vram = plan["cards"], plan["vram"]

    # --- hard gate: KV must fit the VRAM pool (KV has allocation priority)
    if plan["kv_total"] > plan["kv_pool"]:
        out["fails"].append(
            f"KV: {users} users x {kvu:.1f} GB = {plan['kv_total']:.1f} GB > "
            f"{plan['kv_pool']:.1f} GB VRAM pool ({ctx_k}K ctx)")
    else:
        out["ok"].append(f"KV {plan['kv_total']:.1f} GB fits {plan['kv_pool']:.1f} GB VRAM pool")
    out["max_users_kv"] = int(plan["kv_pool"] // kvu) if kvu else 0

    # --- hard gate: weights placement (cards + RAM tier + NVMe spill)
    if w:
        if engine == "1CatRT":
            free = plan["kv_pool"] - plan["kv_total"] - 2.0 * cards
            if plan["w"] > free:
                out["fails"].append(
                    f"residency (1Cat): {plan['w']:.0f} GB weights must be in VRAM; "
                    f"only {max(0, free):.0f} GB free after KV+graphs "
                    "(no expert offload in vLLM)")
            else:
                out["ok"].append(f"weights {plan['w']:.0f} GB resident in {vram} GB VRAM")
        else:
            room = plan["kv_pool"] - plan["kv_total"] + ram_in_gb + nvme_in_gb
            if plan["w"] + plan["tables"] > room:
                out["fails"].append(
                    f"residency: {plan['w']:.0f} GB weights + {plan['tables']:.0f} GB table "
                    f"exceed VRAM+RAM+NVMe ({room:.0f} GB)")
            else:
                out["ok"].append(
                    f"weights {plan['w']:.0f} GB: {plan['resident_w']:.0f} VRAM + "
                    f"{plan['tier']:.0f} RAM tier + {plan['spill']:.0f} NVMe spill")
            if plan["spill"] > 0.6 * plan["w"]:
                out["warns"].append(
                    f"expert spill {plan['spill']:.0f} GB dominates on NVMe — streaming "
                    "experts at 5 GB/s gives single-digit tok/s; raise system RAM")
    if engine == "Strata-V100" and w and w > 48.0:
        out["warns"].append(
            f"weights {w:.0f} GB exceed the 48 GiB pinned-arena invariant — cold "
            "experts stream from SSD (past 48 GiB: single-digit tok/s)")

    # --- RAM gate (hard only for engines without SSD expert streaming)
    pools = build_pools(model, engine, config, quant, users, kvu, plan,
                        ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb)
    out["pools"] = pools
    out["plan"] = {kk: plan.get(kk, 0) for kk in
                   ("resident_w", "tier", "spill", "kv_total", "w")}
    ram_used = next((p["used"] for p in pools if p["name"] == "System RAM"), 0)
    if ram_used > ram_in_gb:
        msg = (f"host RAM: engine needs {ram_used:.0f} GB > configured {ram_in_gb:.0f} GB "
               "(see pools)")
        if engine == "1CatRT" or engine not in SPILL_ENGINES:
            out["fails"].append(msg)
        else:
            out["warns"].append(msg + " — overflow streams from NVMe (slow)")

    # --- soft gate: 1Cat KV pool token budget (published box spec)
    pool = POOL_TOKENS.get((model, engine, cards))
    if pool:
        need = users * (ctx_k or 262) * 1000
        if need > 2 * pool:
            out["fails"].append(
                f"KV pool: {users} x {ctx_k}K = {need/1e6:.1f}M tokens > 2x pool {pool/1e6:.2f}M")
        elif need > pool:
            out["warns"].append(
                f"KV pool: {users} x {ctx_k}K = {need/1e6:.1f}M tokens > pool {pool/1e6:.2f}M — "
                "sessions cannot all run at full context simultaneously")

    # --- soft ceiling: bandwidth (HBM + link + NVMe, all from the plan)
    b = ACTIVE_B.get(model, 6.0) * quant_bits(quant)
    frac_res = plan["resident_w"] / w if w else 1.0
    frac_ram = plan["tier"] / w if w else 0.0
    frac_nvme = plan["spill"] / w if w else 0.0
    hbm_link = bw * cards * HBM_EFF
    if sxm or oam:
        link = max(uplink, SXM2_UPLINK_GBPS)
    elif nvlink:
        link = 150.0 * cards
    else:
        link = gen * cards
    f_hbm = (frac_res + (1 - frac_res) * 0.3) * CACHE_HIT
    s_per_token = f_hbm * b / (hbm_link * MTP)
    if frac_ram:
        s_per_token += frac_ram * (1 - CACHE_HIT * frac_res) * b / (link * MTP)
    if frac_nvme:
        s_per_token += frac_nvme * 0.5 * b / (NVME_GBPS * MTP)
    if plan["tables"] >= 50:
        s_per_token += 0.05 / NVME_GBPS          # Engram/n-gram lookups on the hot path
    ceiling = 1.0 / s_per_token / users if s_per_token > 0 else 9999
    out["ceiling_tps_user"] = round(ceiling, 1)
    out["resident_frac"] = round(frac_res, 2)
    out["bytes_per_token_gb"] = round(b, 2)
    return out

def validate_value(tps, ceiling):
    if tps <= ceiling * 1.0:
        return "ok"
    if tps <= ceiling * TOLERANCE:
        return "warn"
    return "fail"

ENGINE_NOTES = {
 "1CatRT": "vLLM fork: weights + KV pool fully in VRAM (TP shards), MTP drafting, "
              "PLE in host RAM, KV pool token budget on the box; no expert offload.",
 "Lapilli":   "Basalt: KV sharded on cards (int8 for Flash-Next/Qwen4, fp16 for Hy4/Coder), "
              "hot experts fill VRAM, RAM tier under --ram-reserve-mib, PLE/Engram streamed "
              "from NVMe (mmap); slots = max-running.",
 "Maya":      "hot expert pool in VRAM, trunk resident, n-gram table streamed from NVMe, "
              "12 GiB headroom, MTP x4; --parallel exists for some families only.",
 "Strata-V100": "pinned 48 GiB RAM arena (AGENTS invariant) + conv-cache 12 + keep 8, "
              "cold experts mmap from SSD, KV int8 on cards; 524K continuity native.",
}

ENGINE_CPU = {          # curated: host cores the engine wants (slots are GPU-side)
    "1CatRT": 8, "Lapilli": 12, "Strata-V100": 16, "Maya": 16,
}

SYSTEMS = {             # curated stage-2 presets (cores / RAM GB / NVMe GB)
    "Laptop (Strata)":              {"cores": 14, "ram_gb": 64,  "nvme_gb": 1024},
    "Desktop (16c / 128 GB)":       {"cores": 16, "ram_gb": 128, "nvme_gb": 2048},
    "2x V100 server (VFIO VM)":     {"cores": 32, "ram_gb": 96,  "nvme_gb": 2048},
    "4-slot SXM2/OAM server":       {"cores": 64, "ram_gb": 128, "nvme_gb": 2048},
    "Minimum (8c / 64 GB)":         {"cores": 8,  "ram_gb": 64,  "nvme_gb": 1024},
}

PRICE_EST = {           # curated fallbacks where MSRP is not public (street, USD)
    "tesla p100 16gb": 300, "tesla v100 16gb": 600, "tesla v100s 32gb": 900,
    "a100 40gb": 6500, "a100 80gb": 9000, "h100 sxm 80gb": 25000,
    "h200 sxm 141gb": 30000, "a30 24gb": 3500, "a40 48gb": 3000,
    "l40s 48gb": 7000, "mi50 16gb": 200, "mi210 64gb": 6500,
    "mi250x 128gb": 9000, "mi300x": 12000,
}

CARRIER_PER_CARD = 140.0   # SXM/OAM carrier + cooling, per card (2x=280, 4x=560)


def engine_gpu_ok(engine, gname):
    """curated: which engines have published builds for this GPU class"""
    g = gname.lower()
    v100 = "v100" in g
    amd = bool(re.search(r"radeon|\brx\s*\d|mi\d+|instinct|7900|7800|6800", g))
    if engine in ("Lapilli", "1CatRT"):
        return v100
    if engine == "Maya":
        return not amd
    return True


def recommend(model, engine, quant, users, ctx_k, min_tps, ram_in_gb,
              nvme_in_gb, gpus, arch=None, table=None, top=10):
    """Rank (GPU x cards x format) for the requirements; cheapest viable first."""
    kv_bits = KV_BITS.get((model, engine), 16)
    rows = []
    for k, spec in gpus.items():
        if not spec.get("valid") or not engine_gpu_ok(engine, k):
            continue
        price = spec.get("msrp_usd") or PRICE_EST.get(k) or 0
        fmts = spec.get("formats") or ["PCIe"]
        for fmt in fmts:
            for n in range(1, 17):
                config = f"{n}x {fmt} {spec['vram_gb']}"
                res = check(model, engine, config, quant, users, ctx_k=ctx_k,
                            ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb,
                            arch=arch, table=table, gpu=spec)
                if res.get("skipped"):
                    continue
                ceil = res.get("ceiling_tps_user")
                cost = (n * price + (CARRIER_PER_CARD * n if fmt != "PCIe" else 0)
                        if price else None)
                plan = res.get("plan", {})
                ok = not res.get("fails")
                rows.append({
                    "gpu": spec.get("name", k), "key": k, "format": fmt,
                    "cards": n, "config": config,
                    "vram_total": n * spec["vram_gb"],
                    "ceiling": ceil, "feasible": ok,
                    "meets": bool(ok and ceil and ceil >= (min_tps or 0)),
                    "cost": cost or None,
                    "price_each": price or None,
                    "placement": (f"{plan.get('resident_w', 0):.0f} VRAM"
                                  f" + {plan.get('tier', 0):.0f} RAM"
                                  f" + {plan.get('spill', 0):.0f} SSD"),
                    "ram_used": res.get("ram_used_gb"),
                    "fails": res.get("fails", [])[:1],
                })
    rows.sort(key=lambda r: (not r["feasible"], not r["meets"],
                             r["cost"] if r["cost"] else 10 ** 9,
                             -(r["ceiling"] or 0)))
    out, seen = [], set()
    for r in rows:
        key = (r["key"], r["format"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= top:
            break
    return out


def baseline(model, quant, users, ctx_k, kv_bits=16, arch=None, table=None,
             config="2x SXM2 32", ram_in_gb=96, nvme_in_gb=1024, gpu=None):
    """Engine-agnostic floor: exact bytes + pools. No placement policy here."""
    lay = LAYOUT.get(model, {}).get(quant, {})
    w = lay.get("w") or lay.get("pack")
    kvu, kv_formula = kv_gb_user(model, min(ctx_k or 262, 1024), kv_bits, arch=arch)
    plan = allocation_plan(model, "Lapilli", config, quant, users, kvu, w or 0,
                           ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb,
                           layout=lay, table=table, gpu=gpu)   # pool math only
    vram = plan["vram"]
    cards = plan["cards"]
    kv_total = plan["kv_total"]
    tables = plan["tables"]
    floors = {
        "all_vram": (w or 0) + kv_total <= vram - RESERVE_GB * cards,
        "vram_ram": (w or 0) + kv_total <= vram - RESERVE_GB * cards + ram_in_gb,
        "vram_ram_ssd": (w or 0) + kv_total + tables <= vram + ram_in_gb + nvme_in_gb,
    }
    return {"weights_gb": w, "kv_gb_user": round(kvu, 2), "kv_gb_total": round(kv_total, 1),
            "table_gb": tables, "kv_formula": kv_formula,
            "pools": {"vram": vram, "ram": ram_in_gb, "nvme": nvme_in_gb, "cards": cards},
            "floors": floors}

def engine_matrix(model, quant, config, users, ctx_k, kv_bits=None,
                  ram_in_gb=96, nvme_in_gb=1024, arch=None, table=None, gpu=None,
                  engines=("1CatRT", "Lapilli", "Maya", "Strata-V100")):
    """Feasibility overlay per engine on the SAME hardware: placement + class + ceiling."""
    rows = []
    gname = ((gpu or {}).get("name") or "V100").lower()
    for eng in engines:
        ph = check(model, eng, config, quant, users, kv_bits=kv_bits, ctx_k=ctx_k,
                   ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb, arch=arch, table=table,
                   gpu=gpu)
        plan = allocation_plan(model, eng, config, quant, users,
                               kv_gb_user(model, min(ctx_k or 262, 1024),
                                          kv_bits or KV_BITS.get((model, eng), 16),
                                          arch=arch)[0],
                               LAYOUT.get(model, {}).get(quant, {}).get("w")
                               or LAYOUT.get(model, {}).get(quant, {}).get("pack") or 0,
                               ram_in_gb=ram_in_gb, nvme_in_gb=nvme_in_gb, table=table)
        if ph["fails"]:
            state, cls = "IMPOSSIBLE", "x"
        elif plan["spill"] > 0:
            state, cls = "SSD expert stream (slow)", "spill"
        elif plan["tier"] > 0:
            state, cls = "RAM tier (link penalty)", "tier"
        else:
            state, cls = "fully resident in VRAM", "resident"
        notes = ENGINE_NOTES.get(eng, "")
        is_v100 = "v100" in gname
        is_amd = bool(re.search(r"radeon|\brx\s*\d|mi\d+|instinct|7900|7800|6800", gname))
        if eng in ("Lapilli", "1CatRT") and not is_v100:
            state, cls = f"no published builds for {gname} (V100-targeted project)", "x"
        if eng == "Maya" and is_amd:
            notes = "NVIDIA CUDA + AVX2 CPU engine; AMD = CPU mode only. " + notes
        if eng == "Strata-V100" and is_amd:
            notes = "HIP/ROCm builds exist (7900 XTX in production). " + notes
        rows.append({"engine": eng, "state": state, "cls": cls,
                     "placement": f"{plan['resident_w']:.0f} VRAM + {plan['tier']:.0f} RAM"
                                  f" + {plan['spill']:.0f} SSD",
                     "kv_gb": round(plan["kv_total"], 1),
                     "ceiling": ph["ceiling_tps_user"],
                     "fails": ph["fails"], "warns": ph["warns"][:2],
                     "notes": notes})
    return rows
