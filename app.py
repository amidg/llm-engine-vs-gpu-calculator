import json, math, os, re, pathlib
import httpx
from openai import OpenAI
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import db
import physics
import kvcalc
import hf_tables
import gpu_specs
import threading

BASE = pathlib.Path(__file__).parent
GATES = json.loads((BASE / "data" / "benchmarks.json").read_text())
CONFIGS = GATES["configs"]
ENGINES = GATES["engines"]
ARCH_FILE = BASE / "data" / "arch.json"
TABLES_FILE = BASE / "data" / "tables.json"
# canonical repos whose config.json carries the arch fields (release repos are stubs)
ARCH_REPOS = {"Qwen4-35B-A3B": "Qwen/Qwen4-35B-A3B-FP8",
              "Qwen3.8-Flash-Next": "Qwen/Qwen3.8-Flash-Next-FP8",
              "Hy4-Flash": "tencent/Hy4-Flash-FP8",
              "DeepSeek-V4.1-Flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
              "GLM-5.3-Flash": "zai-org/GLM-5.3-Flash"}
# repos to scan for exact n-gram/PLE table bytes (HF on-disk, via header reads)
TABLE_REPOS = {"Qwen4-35B-A3B": ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8"],
               "Qwen3.8-Flash-Next": ["Qwen/Qwen3.8-Flash-Next"],
               "Hy4-Flash": ["tencent/Hy4-Flash"],
               "DeepSeek-V4.1-Flash": ["deepseek-ai/DeepSeek-V4.1-Flash-1017"],
               "GLM-5.3-Flash": ["zai-org/GLM-5.3-Flash"]}
FP16ISH = ("BF16", "F16", "F32")

def load_gpus():
    p = BASE / "data" / "gpus.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}

def llm_client_chain():
    key = os.environ.get("OPENCODE_GO_API_KEY", "")
    if not key:
        return None
    chain = [(os.environ.get("SYNC_BASE_URL", "https://opencode.ai/inference/go/v1"),
              os.environ.get("SYNC_MODEL", "deepseek-v4.1-flash")),
             ("https://opencode.ai/inference/go/v1",
              os.environ.get("SYNC_FALLBACK_MODEL", "hy4-flash"))]
    return key, [(OpenAI(api_key=key, base_url=b, timeout=240,
               default_headers={"x-opencode-session": "v100-calc-gpu-0001"}), m)
               for b, m in chain]

def load_arch():
    arch = {}
    if ARCH_FILE.exists():
        try:
            arch = json.loads(ARCH_FILE.read_text())
        except Exception:
            arch = {}
    fetched = {}
    with httpx.Client(timeout=15, follow_redirects=True) as cl:
        for model, repo in ARCH_REPOS.items():
            if model in arch and kvcalc.derive_kv(arch[model]):
                continue
            try:
                r = cl.get(f"https://huggingface.co/{repo}/raw/main/config.json")
                r.raise_for_status()
                cfg = r.json()
                if kvcalc.derive_kv(cfg):
                    arch[model] = cfg
                    fetched[model] = repo
            except Exception:
                pass
    if fetched:
        ARCH_FILE.write_text(json.dumps(arch))
    return arch

def load_tables():
    if TABLES_FILE.exists():
        try:
            return json.loads(TABLES_FILE.read_text())
        except Exception:
            pass
    return {}

def scan_tables_bg():
    tables = load_tables()
    todo = [(m, r) for m, rs in TABLE_REPOS.items() for r in rs
            if r not in {v.get("repo") for v in tables.get(m, {}).values()}]
    if not todo:
        return
    try:
        with httpx.Client(timeout=60, follow_redirects=True) as cl:
            for m, r in todo:
                res = hf_tables.scan_tables(cl, r)
                for dt, e in (res or {}).items():
                    if e["gb"] < 0.5:
                        continue
                    tables.setdefault(m, {})[dt] = {**e, "repo": r}
        TABLES_FILE.write_text(json.dumps(tables))
    except Exception:
        pass
    app.state.tables = tables

def table_variant(model, variant):
    """variant: 'pack' -> LAYOUT-compressed; dtype ('BF16','F8_E4M3',...) -> HF bytes."""
    if not variant or variant == "pack":
        return None
    t = getattr(app.state, "tables", {})
    e = t.get(model, {}).get(variant)
    if not e:
        return None
    return {"gb": e["gb"], "shards": e["shards"], "src": f"{variant} HF"}

def default_table_variant(model):
    t = getattr(app.state, "tables", {}).get(model, {})
    for dt in FP16ISH:
        if dt in t:
            return dt
    return "pack"

app = FastAPI(title="llm engine-vs-gpu calculator")

@app.post("/api/gpu-lookup")
def gpu_lookup(payload: dict):
    name = (payload.get("name") or "").strip()
    if not name:
        return JSONResponse({"error": "name required"}, 400)
    gpus = load_gpus()
    k = name.lower()
    if k in gpus and gpus[k].get("valid") and not payload.get("refresh"):
        return {"gpu": gpus[k], "cached": True}
    cc = llm_client_chain()
    if not cc:
        return JSONResponse({"error": "OPENCODE_GO_API_KEY not set"}, 500)
    key, clients = cc
    with httpx.Client(timeout=40, follow_redirects=True, headers=gpu_specs.UA) as cl:
        pages = gpu_specs.gather(cl, name)
    if not pages:
        return JSONResponse({"error": f"no spec pages found for {name}"}, 404)
    for client, model in clients:
        g = gpu_specs.extract(client, model, name, pages)
        if g and g.get("valid"):
            g["name"] = name
            g["sources"] = [s for s, _ in pages]
            gpus[k] = g
            (BASE / "data" / "gpus.json").write_text(json.dumps(gpus, indent=1))
            return {"gpu": g, "model_used": model, "sources": g["sources"]}
    return JSONResponse({"error": f"LLM extraction failed/invalid for {name}",
                         "pages": [s for s, _ in pages]}, 502)

@app.post("/api/gpu-text")
def gpu_text(payload: dict):
    """Extract specs from pasted TechPowerUp (or any spec page) text using the
    same LLM backend. TPU serves a JS challenge to plain HTTP clients, so this
    is the reliable TechPowerUp path."""
    name = (payload.get("name") or "").strip()
    text = payload.get("text") or ""
    if not name or len(text) < 200:
        return JSONResponse({"error": "name and >=200 chars of page text required"}, 400)
    cc = llm_client_chain()
    if not cc:
        return JSONResponse({"error": "OPENCODE_GO_API_KEY not set"}, 500)
    key, clients = cc
    pages = [(payload.get("source") or "user-pasted TechPowerUp text", text[:80000])]
    for client, model in clients:
        g = gpu_specs.extract(client, model, name, pages)
        if g and g.get("valid"):
            g["name"] = name
            g["sources"] = [pages[0][0]]
            gpus = load_gpus()
            gpus[name.lower()] = g
            (BASE / "data" / "gpus.json").write_text(json.dumps(gpus, indent=1))
            return {"gpu": g, "model_used": model}
    return JSONResponse({"error": f"LLM extraction failed/invalid for {name}"}, 502)

@app.get("/api/gpus")
def gpus():
    return load_gpus()

@app.post("/api/recommend")
def recommend(payload: dict):
    model = payload.get("model")
    engine = payload.get("engine")
    if not model or not engine:
        return JSONResponse({"error": "model+engine required"}, 400)
    users = int(payload.get("users") or 1)
    ctx_k = int(payload.get("ctx_k") or 262)
    ram_in = float(payload.get("ram_gb") or 96)
    nvme_in = float(payload.get("nvme_gb") or 1024)
    min_tps = float(payload.get("min_tps") or 0)
    quant = payload.get("quant")
    tbl = table_variant(model, payload.get("table_variant",
                                           default_table_variant(model)))
    rows = physics.recommend(model, engine, quant, users, ctx_k, min_tps,
                             ram_in, nvme_in, load_gpus(),
                             arch=app.state.arch.get(model), table=tbl,
                             top=int(payload.get("top") or 10))
    return {"rows": rows, "cpu_req": physics.ENGINE_CPU.get(engine)}

@app.post("/api/result-matrix")
def result_matrix(payload: dict):
    """Engine/quant options for each GPU entry, independent of stage-1 engine choice."""
    model = payload.get("model")
    if not model or model not in app.state.cache["models"]:
        return JSONResponse({"error": "unknown model"}, 400)
    users = int(payload.get("users") or 1)
    ctx_k = int(payload.get("ctx_k") or 262)
    ram_in = float(payload.get("ram_gb") or 96)
    nvme_in = float(payload.get("nvme_gb") or 1024)
    tbl = table_variant(model, payload.get("table_variant",
                                           default_table_variant(model)))
    gpus = load_gpus()
    quants = sorted(set(physics.LAYOUT.get(model, {}))
                    | {c.get("quant") for c in app.state.cache["models"][model]["cells"]
                       if c.get("quant")})
    out = []
    for entry in payload.get("gpus") or []:
        spec = gpus.get((entry.get("gpu") or "").lower())
        if not spec:
            out.append({"gpu": entry.get("gpu"), "rows": []})
            continue
        n = int(entry.get("cards") or 1)
        fmt = entry.get("fmt") or "PCIe"
        config = f"{n}x {fmt} {spec['vram_gb']}"
        rows = []
        for quant in quants:
            for eng in ENGINES:
                ph = physics.check(model, eng, config, quant, users, ctx_k=ctx_k,
                                   ram_in_gb=ram_in, nvme_in_gb=nvme_in,
                                   arch=app.state.arch.get(model), table=tbl, gpu=spec)
                cell = find_cell(model, eng, config, quant)
                tps, verified, src = None, False, ""
                if cell and cell.get("anchors"):
                    tps, st, _ = interp(cell["anchors"], users)
                    verified, src = True, cell.get("src", "")
                else:
                    tps = ph.get("ceiling_tps_user")
                rows.append({"quant": quant, "engine": eng,
                             "tps": round(tps, 1) if tps is not None else None,
                             "verified": verified, "src": src,
                             "supported": physics.engine_gpu_ok(eng, entry["gpu"]),
                             "feasible": not ph.get("fails"),
                             "fails": ph.get("fails", [])[:1],
                             "placement": (f"{ph['plan']['resident_w']:.0f} VRAM + "
                                           f"{ph['plan']['tier']:.0f} RAM + "
                                           f"{ph['plan']['spill']:.0f} SSD"
                                           if ph.get("plan") else ""),
                             "ceiling": ph.get("ceiling_tps_user")})
        rows.sort(key=lambda r: (not r["supported"], not r["feasible"], not r["verified"],
                                 -(r["tps"] or 0)))
        out.append({"gpu": spec.get("name", entry["gpu"]), "key": entry["gpu"],
                    "config": config, "rows": rows})
    return {"model": model, "quants": quants, "entries": out}

ENG_URLS = [
    ("Lapilli", "https://raw.githubusercontent.com/chris83-dev/lapilli-v100/main/README.md"),
    ("Maya", "https://raw.githubusercontent.com/mw00/project-maya/main/README.md"),
    ("1CatRT", "https://raw.githubusercontent.com/1CatAI/1CatRT/main/RELEASE.md"),
    ("Strata-V100", "https://raw.githubusercontent.com/Niko1221/Strata/main/README.md"),
]

def cfg_label(gpus, gbm, ic):
    try:
        gpus, gbm = int(gpus), int(gbm)
    except Exception:
        return None
    if not (1 <= gpus <= 64) or not (4 <= gbm <= 256):
        return None
    if ic == "NVLink":
        ic = "SXM2"
    if ic not in ("PCIe", "SXM2", "SXM3", "SXM4", "SXM5", "SXM6", "OAM"):
        return None
    return f"{gpus}x {ic} {gbm}"

def gates_meta(model, engine, config):
    for c in GATES["models"][model]["cells"]:
        if c["engine"] == engine and c["config"] == config:
            return c
    return {}

def build_state():
    c = db.conn()
    rows = db.all_rows(c)
    idx = {}
    for r in rows:
        cfg = cfg_label(r["gpus"], r["gbm"], r["interconnect"])
        if not cfg:
            continue
        k = (r["model"], r["engine"], cfg, r["quant"])
        cell = idx.setdefault(k, {"anchors": [], "ctx": 0, "measured": False,
                                  "src": set(), "origin": set()})
        cell["anchors"].append({"u": r["users"], "tps": r["tps"],
                                "measured": bool(r["measured"])})
        cell["ctx"] = max(cell["ctx"], r["ctx_k"] or 0)
        cell["measured"] = cell["measured"] or bool(r["measured"])
        cell["origin"].add(r["origin"])
        if r["quote"]:
            cell["src"].add(r["quote"][:160])
    state = {"updated": GATES["updated"], "configs": CONFIGS, "engines": ENGINES,
             "models": {}}
    for model, m in GATES["models"].items():
        cells = []
        for eng in ENGINES:
            for cfg in CONFIGS:
                meta = gates_meta(model, eng, cfg)
                for quant, cell in sorted(
                        [(k[3], v) for k, v in idx.items()
                         if k[0] == model and k[1] == eng and k[2] == cfg]):
                    anchors = sorted(cell["anchors"], key=lambda a: a["u"])
                    cells.append({
                        "engine": eng, "config": cfg, "quant": quant,
                        "anchors": [{"u": a["u"], "tps": a["tps"], "measured": a.get("measured")}
                                for a in anchors],
                        "ctx": cell["ctx"] or meta.get("ctx", 0),
                        "status": "m" if cell["measured"] else "e",
                        "src": " | ".join(sorted(cell["src"]))[:400],
                        "origin": "+".join(sorted(cell["origin"])),
                        "vram": meta.get("vram", 0),
                        "ram_base": meta.get("ram_base", 0),
                        "ram_per_user": meta.get("ram_per_user", 0),
                        "max_users": meta.get("max_users"),
                    })
                if not any(k[1] == eng and k[2] == cfg
                           for k in idx if k[0] == model):
                    if meta:
                        cells.append({**meta, "anchors": []})
        state["models"][model] = {
            "hf_repos": m["hf_repos"], "packs": m["packs"], "cells": cells}
    # structural X gates: keep from JSON
    for model, m in GATES["models"].items():
        existing = {(c["engine"], c["config"]) for c in state["models"][model]["cells"]}
        for cell in m["cells"]:
            if cell.get("status") == "x" and (cell["engine"], cell["config"]) not in existing:
                state["models"][model]["cells"].append(cell)
    c.close()
    return state

def find_cell(model, engine, config, quant=None):
    st = app.state.cache
    best = None
    for c in st["models"][model]["cells"]:
        if c["engine"] == engine and c["config"] == config:
            if quant and c.get("quant") == quant:
                return c
            if not best:
                best = c
    return best

def interp(anchors, users):
    pts = sorted(anchors, key=lambda a: a["u"])
    exact = next((a for a in pts if a["u"] == users), None)
    exact_measured = bool(exact and exact.get("measured"))
    def label(base):
        if base == "measured" and not exact_measured:
            return "estimate"
        return base
    if len(pts) == 1:
        a = pts[0]
        alpha = 0.28
        if users <= a["u"]:
            return a["tps"], label("measured" if exact else "flat"), alpha
        return a["tps"] * (users / a["u"]) ** -alpha, "extrapolated", alpha
    if users <= pts[0]["u"]:
        return pts[0]["tps"], label("measured" if exact else "flat"), 0.0
    for p, q in zip(pts, pts[1:]):
        if p["u"] <= users <= q["u"]:
            lu = (math.log(users) - math.log(p["u"])) / (math.log(q["u"]) - math.log(p["u"]))
            alpha = math.log(p["tps"] / q["tps"]) / math.log(q["u"] / p["u"])
            t = math.exp(math.log(p["tps"]) + lu * (math.log(q["tps"]) - math.log(p["tps"])))
            return t, label("measured" if exact else "interpolated"), alpha
    p, q = pts[-2], pts[-1]
    alpha = math.log(p["tps"] / q["tps"]) / math.log(q["u"] / p["u"])
    return q["tps"] * (users / q["u"]) ** -alpha, "extrapolated", alpha

@app.on_event("startup")
def startup():
    c = db.conn()
    seeded = db.seed_if_empty(c)
    c.close()
    app.state.cache = build_state()
    app.state.seeded = seeded
    app.state.arch = load_arch()
    app.state.tables = load_tables()
    threading.Thread(target=scan_tables_bg, daemon=True).start()

@app.get("/api/state")
def state():
    app.state.cache = build_state()
    st = app.state.cache
    st["tables"] = getattr(app.state, "tables", {})
    st["table_defaults"] = {m: default_table_variant(m) for m in st["models"]}
    st["gpus"] = load_gpus()
    st["systems"] = physics.SYSTEMS
    st["cpu_req"] = physics.ENGINE_CPU
    return st

@app.post("/api/calc")
def calc(payload: dict):
    model, engine, config = payload["model"], payload["engine"], payload["config"]
    quant = payload.get("quant")
    users = max(1, int(payload.get("users", 1)))
    price = float(payload.get("gpu_price", 0) or 0)
    ctx_k = int(payload.get("ctx_k", 262) or 262)
    ram_in = float(payload.get("ram_gb", 96) or 96)
    nvme_in = float(payload.get("nvme_gb", 1024) or 1024)
    sxm2_extra = float(payload.get("sxm2_extra", 0) or 0) if "SXM2" in config else 0.0
    if model not in app.state.cache["models"]:
        return JSONResponse({"error": f"unknown model {model}"}, 400)
    cell = find_cell(model, engine, config, quant)
    if not cell and payload.get("gpu_name"):
        cell = {"quant": quant or next(iter(sorted(
                    {c.get("quant") for c in app.state.cache["models"][model]["cells"]
                     if c.get("quant")})), None),
                "anchors": [], "status": "-", "src": ""}
    if not cell:
        return JSONResponse({"error": "no such combination"}, 400)
    cards = int(config.split("x")[0])
    out = {"model": model, "engine": engine, "config": config, "cards": cards,
           "quant": cell.get("quant", ""), "status": cell.get("status"),
           "reason": cell.get("reason"), "src": cell.get("src", ""),
           "origin": cell.get("origin", "seed"),
           "ctx_k": cell.get("ctx") or cell.get("ctx_k", 0),
           "ctx_used_k": ctx_k,
           "vram_gb": cell.get("vram", 0),
           "ram_gb": round(cell.get("ram_base", 0)
                           + users * cell.get("ram_per_user", 0), 1),
           "max_users": cell.get("max_users"), "anchors": cell.get("anchors", []),
           "quants": sorted({c["quant"] for c in app.state.cache["models"][model]["cells"]
                             if c["engine"] == engine and c["config"] == config and c.get("quant")})}
    # engine-agnostic floor + per-engine feasibility overlay (same hardware)
    tbl = table_variant(model, payload.get("table_variant",
                                           default_table_variant(model)))
    gpu_spec = load_gpus().get((payload.get("gpu_name") or "").lower())
    kb = physics.KV_BITS.get((model, engine), 16)
    out["gpu_spec"] = gpu_spec
    out["baseline"] = physics.baseline(model, out["quant"], users, ctx_k, kb,
                                       arch=app.state.arch.get(model), table=tbl,
                                       config=config, ram_in_gb=ram_in, nvme_in_gb=nvme_in,
                                       gpu=gpu_spec)
    out["matrix"] = physics.engine_matrix(model, out["quant"], config, users, ctx_k,
                                          kv_bits=kb, ram_in_gb=ram_in, nvme_in_gb=nvme_in,
                                          arch=app.state.arch.get(model), table=tbl,
                                          gpu=gpu_spec)
    ph = physics.check(model, engine, config, out["quant"], users,
                       ctx_k=ctx_k, ram_base_gb=cell.get("ram_base", 0),
                       ram_in_gb=ram_in, nvme_in_gb=nvme_in,
                       arch=app.state.arch.get(model), table=tbl, gpu=gpu_spec)
    out["table_used"] = (f"{tbl['src']} {tbl['gb']} GB x{tbl['shards']} shards"
                         if tbl else "pack-embedded table")
    out["physics"] = ph
    if cell.get("status") == "x":
        out["verdict"] = (f"CAPACITY GATE: {out['reason']} — engine has no published "
                          "build for this shape; number below is a physics estimate")
        out["status"] = "estimate"
        return out
    cell_ctx = cell.get("ctx") or cell.get("ctx_k") or 0
    if cell_ctx and ctx_k > cell_ctx:
        out["verdict"] = (f"NOT SUPPORTED: {ctx_k}K context exceeds this pack/profile "
                          f"maximum of {cell_ctx}K (start-refused).")
        out["status"] = "estimate"
        return out
    if not out["anchors"]:
        out["verdict"] = "No published numbers for this combination — showing physics estimate."
        out["status"] = "estimate"
        return out
    mu = out["max_users"]
    if mu and users > mu:
        out["verdict"] = f"Capacity: exceeds the {mu}-user ceiling for this cell (KV/PCIe math)."
        out["status"] = "estimate"
        return out
    t, st, alpha = interp(out["anchors"], users)
    out["interp"], out["decay_exponent"] = st, round(alpha, 3)
    out["formula"] = "per-user tps ~ u^-alpha between published anchors (log-log)"
    # --- physics validation of the produced number
    if ph["fails"]:
        out["verdict"] = ("PUBLISHED number, but this shape fails capacity gates: "
                          + "; ".join(ph["fails"]) + " — treated as estimate")
        out["status"] = "estimate"
        return out
    for a in out["anchors"]:
        ph_a = physics.check(model, engine, config, out["quant"], a["u"],
                             ctx_k=ctx_k, ram_base_gb=cell.get("ram_base", 0),
                             ram_in_gb=ram_in, nvme_in_gb=nvme_in,
                             arch=app.state.arch.get(model), table=tbl,
                             gpu=gpu_spec)
        v = physics.validate_value(a["tps"], ph_a["ceiling_tps_user"])
        if v == "fail":
            ph["warns"].append(
                f"published anchor {a['tps']} t/s @ {a['u']}u exceeds modelled bandwidth "
                f"ceiling {ph_a['ceiling_tps_user']} (at {a['u']}u) by >{physics.TOLERANCE}x — verify the source")
    if st in ("interpolated", "extrapolated", "flat", "estimate"):
        v = physics.validate_value(t, ph["ceiling_tps_user"])
        if v == "fail":
            out["tps_per_user"] = round(ph["ceiling_tps_user"], 1)
            out["interp"] = f"capped at physical ceiling ({ph['ceiling_tps_user']} t/s)"
            t = out["tps_per_user"]
        elif v == "warn":
            ph["warns"].append(
                f"interpolated {round(t,1)} t/s is {(t/ph['ceiling_tps_user']):.1f}x the "
                f"modelled ceiling {ph['ceiling_tps_user']} — within tolerance only via "
                "MTP/prefetch assumptions; treat as optimistic")
    out["tps_per_user"] = round(t, 1)
    out["tps_total"] = round(t * users, 1)
    cap = cards * price + sxm2_extra
    if price > 0:
        out["box_cost"] = cap
        out["sxm2_extra"] = sxm2_extra
        out["tps_per_1k"] = round(t * users / (cap / 1000.0), 1)
        best = 0
        for u in range(1, (mu or 16) + 1):
            tu, _, _ = interp(out["anchors"], u)
            if tu >= 50:
                best = u
            else:
                break
        out["users_at_50"] = best
        out["usd_per_user_at_50"] = round(cap / best) if best else None
    return out

@app.get("/api/rows")
def rows():
    c = db.conn()
    r = db.all_rows(c)
    c.close()
    return {"count": len(r), "rows": r}

SYNC_PROMPT = """You are extracting V100 benchmark data from an inference-engine README.
Return ONLY a JSON array (no prose, no code fences). One object per benchmark row that
involves NVIDIA V100 GPUs (16 or 32 GB, PCIe or SXM2/NVLink) for these model families:
Qwen3.8-Flash-Next, Hy4-Flash, DeepSeek-V4.1-Flash (incl. 1017/1214/Coder/GSQ-RCO), Qwen4-35B-A3B.
Fields: model (one of the four names), engine (one of: 1CatRT, Lapilli, Strata-V100, Maya),
quant (e.g. NVFP4, UD-Q4_K_XL, IQ3_XXS, Maya-XS, GSQ-RCO IQ3_S), gpus (int),
gbm (16|32), interconnect ("PCIe"|"NVLink"), users (streams; solo=1),
tps (tokens/s PER USER from the WRITING/GENERATION speed column — NEVER the
"prompt reading"/prefill column; divide aggregates by users and say so in quote),
ctx (max context in thousands, 0 if unstated),
measured (true only if text says measured/run; false for projected),
quote (short verbatim snippet).
Skip non-V100 rows. Do not invent rows; [] if none.
README FOLLOWS:\n\n"""

def prefilter(text):
    lines, keep, seen = text.splitlines(), [], set()
    head = [l for l in lines[:400] if l.strip().startswith("|")][:2]
    for l in lines:
        s = l.strip()
        if not s:
            continue
        if s.startswith("#"):
            if re.search(r"v100|sxm2|nvlink|bench|speed|model", s, re.I):
                keep.append(s)
            continue
        if re.search(r"v100|sxm2|nvlink", s, re.I) and re.search(r"\d", s) and s not in seen:
            keep.append(s[:300])
            seen.add(s)
    return "\n".join(head + keep)[:15000]

def llm_extract(client, model, text):
    # OpenCode Go thinking models burn max_tokens on reasoning; 16000 is the floor.
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=16000,
        messages=[{"role": "user", "content": SYNC_PROMPT + prefilter(text)}])
    raw = r.choices[0].message.content or ""
    if not raw.strip():
        return {"ok": False, "error": "empty reply (reasoning budget / refusal)", "raw": ""}
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return {"ok": False, "error": "no JSON array in reply", "raw": raw[:300]}
    try:
        return {"ok": True, "rows": json.loads(m.group(0))}
    except Exception as e:
        return {"ok": False, "error": f"json: {e}", "raw": raw[:300]}

def valid(r):
    fams = {"Qwen3.8-Flash-Next", "Hy4-Flash", "DeepSeek-V4.1-Flash", "Qwen4-35B-A3B"}
    ok = (r.get("model") in fams and r.get("engine") in ENGINES
          and str(r.get("gpus", "")).isdigit() and str(r.get("gbm", "")) in ("16", "32")
          and str(r.get("users", "")).isdigit()
          and isinstance(r.get("tps"), (int, float)) and float(r["tps"]) > 0)
    # decode sanity: these 3-17B-active MoE models never decode >450 t/s on V100s;
    # anything above is a leaked prefill number.
    return ok and float(r["tps"]) <= 450

@app.post("/api/sync")
def sync():
    key = os.environ.get("OPENCODE_GO_API_KEY", "")
    if not key:
        return JSONResponse({"error": "OPENCODE_GO_API_KEY not set"}, 500)
    chain = [
        (os.environ.get("SYNC_BASE_URL", "https://opencode.ai/inference/go/v1"),
         os.environ.get("SYNC_MODEL", "deepseek-v4.1-flash")),
        ("https://opencode.ai/inference/go/v1",
         os.environ.get("SYNC_FALLBACK_MODEL", "hy4-flash")),
    ]
    clients = [(base, model, OpenAI(api_key=key, base_url=base, timeout=180,
               default_headers={"x-opencode-session": "v100-calc-0001"}))
               for base, model in chain]
    winner = None
    c = db.conn()
    results = []
    with httpx.Client(timeout=60, follow_redirects=True) as cl:
        for name, url in ENG_URLS:
            row = {"engine": name, "url": url}
            order = clients if winner is None else \
                [x for x in clients if (x[0], x[1]) == winner] + \
                [x for x in clients if (x[0], x[1]) != winner][:1]
            for base, model, client in order:
                try:
                    rr = cl.get(url)
                    rr.raise_for_status()
                    res = llm_extract(client, model, rr.text)
                    if not res.get("ok") and "no JSON array" not in res.get("error", ""):
                        row = {"engine": name, "url": url, "ok": False,
                               "model_tried": model, "error": res.get("error", "")[:180]}
                        continue
                    n = 0
                    if res.get("ok"):
                        for r in res["rows"]:
                            if valid(r):
                                n += db.upsert(c, r, name, url)
                    winner = (base, model)
                    row.update({k: v for k, v in res.items() if k != "rows"})
                    row["model_used"] = model
                    row["accepted"] = n
                    row["rejected"] = (len(res.get("rows", [])) - n) if res.get("ok") else 0
                    break
                except Exception as e:
                    row = {"engine": name, "url": url, "ok": False,
                           "model_tried": model, "error": str(e)[:180]}
            results.append(row)
    total = c.execute("SELECT COUNT(*) n FROM rows").fetchone()["n"]
    c.commit()
    c.close()
    app.state.cache = build_state()
    return {"model_used": f"{winner[1]} @ {winner[0]}" if winner else "none",
            "db_rows": total, "results": results}

@app.get("/api/model-card")
def model_card(repo: str = Query(...)):
    repo = repo.strip().strip("/")
    try:
        with httpx.Client(timeout=20) as cl:
            r = cl.get(f"https://huggingface.co/api/models/{repo}",
                       params={"config": "true"})
            r.raise_for_status()
            j = r.json()
            card = {"id": j.get("id"),
                    "arch": (j.get("config") or {}).get("architectures"),
                    "params_b": round(((j.get("safetensors") or {}).get("total") or 0) / 1e9, 1),
                    "downloads": j.get("downloads"),
                    "gguf_files": sorted(f["rfilename"] for f in j.get("siblings", [])
                                         if f["rfilename"].endswith(".gguf"))[:60]}
            try:
                rr = cl.get(f"https://huggingface.co/{repo}/raw/main/README.md")
                y = rr.text.split("---")
                if len(y) > 2:
                    for key in ("context_length", "model_name", "license",
                                "base_model", "quantization"):
                        mres = re.search(rf"^{key}\s*:.*", y[1], re.M)
                        if mres:
                            card[key] = mres.group(0)[:200]
            except Exception:
                pass
            try:
                rr = cl.get(f"https://huggingface.co/{repo}/raw/main/config.json")
                if rr.status_code == 200:
                    cfg = rr.json()
                    d = kvcalc.derive_kv(cfg)
                    if d:
                        card["kv_derivation"] = d
            except Exception:
                pass
            try:
                tb = hf_tables.scan_tables(cl, repo)
                if tb:
                    card["tables_hf"] = tb
            except Exception:
                pass
            return card
    except httpx.HTTPStatusError as e:
        return JSONResponse({"error": f"HF {e.response.status_code} for {repo}"}, 404)
    except Exception as e:
        return JSONResponse({"error": f"lookup failed: {e}"}, 502)

app.get("/")(lambda: FileResponse(BASE / "static" / "index.html"))
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
