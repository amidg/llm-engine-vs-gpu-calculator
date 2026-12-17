"""Exact n-gram/PLE table bytes from HuggingFace metadata (no model downloads).

Technique from alvarobartt/hf-mem: read only metadata —
  1. model.safetensors.index.json: tensor names -> shard files.
  2. Range-read the FIRST 2 MB of each shard that holds a table tensor:
     the safetensors header is a JSON block at offset 0 listing every
     tensor's dtype + byte offsets. Sum the tensors matching
     (ple|ngram|engram) exactly.
GGUF quantized packs are NOT parsed; their sizes come from the model-card
file listing (siblings + Size) and the curated LAYOUT facts.
"""
import json, re
from concurrent.futures import ThreadPoolExecutor

GB = 2 ** 30
TABLE_PAT = re.compile(r"(?:^|\.)(?:ple|ngram|engram)(?:[._0-9]|$)", re.I)
HDR = "bytes=0-2097151"

def scan_tables(client, repo):
    """{dtype: {gb, tensors, shards}} for PLE/ngram/engram tensors in repo."""
    try:
        r = client.get(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json")
        if r.status_code != 200:
            return None
        wm = r.json().get("weight_map", {})
    except Exception:
        return None
    names = [n for n in wm if TABLE_PAT.search(n)]
    if not names:
        return None
    files = sorted(set(wm[n] for n in names))

    def one(f):
        try:
            rr = client.get(f"https://huggingface.co/{repo}/resolve/main/{f}",
                            headers={"Range": HDR})
            raw = rr.content
            hlen = int.from_bytes(raw[:8], "little")
            meta = json.loads(raw[8:8 + hlen])
        except Exception:
            return []
        hits = []
        for k, v in meta.items():
            if k == "__metadata__" or not TABLE_PAT.search(k):
                continue
            hits.append((v.get("dtype", "?"), v["data_offsets"][1] - v["data_offsets"][0]))
        return hits

    out = {}
    with ThreadPoolExecutor(8) as ex:
        shard_hits = list(ex.map(one, files[:64]))
    for f, hits in zip(files[:64], shard_hits):
        for dt, sz in hits:
            e = out.setdefault(dt, {"gb": 0.0, "tensors": 0, "shards": set()})
            e["gb"] += sz / GB
            e["tensors"] += 1
            e["shards"].add(f)
    for e in out.values():
        e["shards"] = len(e["shards"])
        e["gb"] = round(e["gb"], 1)
    return out or None
