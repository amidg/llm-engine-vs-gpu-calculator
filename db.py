import sqlite3, json, pathlib, datetime

DB_PATH = pathlib.Path(__file__).parent / "data" / "benchmarks.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS rows (
  id INTEGER PRIMARY KEY,
  model TEXT NOT NULL, engine TEXT NOT NULL, quant TEXT NOT NULL,
  gpus INTEGER, gbm INTEGER, interconnect TEXT,
  users INTEGER, tps REAL, ctx_k INTEGER,
  measured INTEGER, quote TEXT,
  source_engine TEXT, source_url TEXT,
  origin TEXT DEFAULT 'llm',
  updated_at TEXT,
  UNIQUE(model, engine, quant, gpus, gbm, interconnect, users)
);
"""

def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c

def upsert(c, r, source_engine, source_url, origin="llm"):
    now = datetime.datetime.now().isoformat(timespec="seconds")
    cur = c.execute("""INSERT INTO rows
      (model,engine,quant,gpus,gbm,interconnect,users,tps,ctx_k,measured,quote,
       source_engine,source_url,origin,updated_at)
      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(model,engine,quant,gpus,gbm,interconnect,users)
      DO UPDATE SET tps=excluded.tps, ctx_k=excluded.ctx_k, measured=excluded.measured,
       quote=excluded.quote, source_engine=excluded.source_engine,
       source_url=excluded.source_url, origin=excluded.origin,
       updated_at=excluded.updated_at""",
      (r["model"], r["engine"], str(r.get("quant") or ""), int(r["gpus"]),
       int(r["gbm"]), str(r.get("interconnect") or ""), int(r["users"]),
       float(r["tps"]), int(r.get("ctx") or 0), 1 if r.get("measured") else 0,
       str(r.get("quote") or "")[:400], source_engine, source_url, origin, now))
    return cur.rowcount

def all_rows(c):
    return [dict(r) for r in c.execute("SELECT * FROM rows ORDER BY model,engine,quant")]

def seed_if_empty(c):
    if c.execute("SELECT COUNT(*) n FROM rows").fetchone()["n"] > 0:
        return 0
    data = json.loads((pathlib.Path(__file__).parent / "data" / "benchmarks.json").read_text())
    n = 0
    for model, m in data["models"].items():
        for cell in m["cells"]:
            for a in cell.get("anchors", []):
                cfg = cell["config"]
                gpus = int(cfg.split("x")[0])
                gbm = int(cfg.split()[-1])
                ic = "NVLink" if "SXM2" in cfg else "PCIe"
                n += upsert(c, {
                    "model": model, "engine": cell["engine"],
                    "quant": cell.get("quant") or "-", "gpus": gpus, "gbm": gbm,
                    "interconnect": ic, "users": a["u"], "tps": a["tps"],
                    "ctx": cell.get("ctx", 0), "measured": cell.get("status") == "m",
                    "quote": cell.get("src", ""),
                }, cell["engine"], "curated-seed", origin="seed")
    c.commit()
    return n
