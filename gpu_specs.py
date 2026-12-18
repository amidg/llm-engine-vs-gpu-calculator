"""GPU characteristics from TechPowerUp (fallback: videocardz / Wikipedia spec
tables) extracted by the same OpenCode LLM backend used for README sync.

Resolution chain for a GPU name:
  1. DuckDuckGo html search: site:techpowerup.com gpu-specs "<name>" -> slug
  2. fetch the TPU page (works where the TPU bot-wall accepts us); if the body
     is a JS challenge, fall through
  3. site:videocardz.net gpu "<name>" page (spec table; bandwidth may be absent
     -> the LLM may derive it from bus width x effective clock, quote required)
  4. Wikipedia list_of_*_graphics_products section rows mentioning the name
Every number must carry a verbatim quote (same extraction discipline as /api/sync).
Cached in data/gpus.json; physics.check consumes {vram_gb, mem_bw_gbps, bus}.
"""
import html as H
import json, re

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
      "Accept-Language": "en-US,en;q=0.9"}

GPU_PROMPT = """Extract GPU hardware characteristics for {name!r} from the spec pages below.
Return ONLY a JSON object (no prose, no fences) with:
  vram_gb (number), mem_bw_gbps (number), memory_type (e.g. HBM2, GDDR7),
  bus (e.g. "PCIe 5.0 x16"), arch (e.g. "Blackwell", "Volta"),
  formats (list of the physical form factors this GPU ships in, each one of
   "PCIe","SXM2","SXM3","SXM4","SXM5","SXM6","OAM"; consumer GeForce/Radeon =
   ["PCIe"] only; include SXM/OAM ONLY if a page states that module variant),
  tdp_w (number), msrp_usd (number, 0 if unknown),
  quote (short verbatim snippet that contains bandwidth and VRAM)
Bandwidth: prefer a stated Memory Bandwidth value; if absent, derive from
bus width x effective memory clock and say so inside quote.
Use ONLY the page text. If a field is not derivable, use null. Pages follow:

"""

def _jina(client, url):
    """reader proxy: our datacenter IP is bot-walled on TPU/DDG/Wikipedia,
    Jina's fetcher is not. Returns plain markdown or None."""
    try:
        r = client.get("https://r.jina.ai/" + url, timeout=50, follow_redirects=True)
        t = r.text
        if r.status_code == 200 and len(t) > 500 and "Permission denied" not in t:
            return t
    except Exception:
        pass
    return None

def _ddg(client, query):
    """headless-safe search: ddg html -> ddg lite -> jina(ddg) -> searx -> bing.
    SearXNG wraps results in /redirect?url= links, so decode those too."""
    urls = []
    try:
        r = client.get("https://html.duckduckgo.com/html/", params={"q": query},
                       headers=UA, timeout=20)
        urls = [H.unescape(u) for u in re.findall(r'result__a[^>]*href="([^"]+)"', r.text)]
        if urls:
            return urls
    except Exception:
        pass
    try:
        r = client.get("https://lite.duckduckgo.com/lite/", params={"q": query},
                       headers=UA, timeout=20)
        urls = [H.unescape(u) for u in re.findall(r'href="(https?://[^"]+)"', r.text)
                if "duckduckgo" not in u]
        if urls:
            return urls
    except Exception:
        pass
    import urllib.parse
    try:
        t = _jina(client, "https://html.duckduckgo.com/html/?q="
                  + urllib.parse.quote(query))
        if t:
            urls = re.findall(r'\]\((https?://[^)]+)\)', t)
            urls += re.findall(r'(?:https?://)?(?:www\.)?techpowerup\.com/gpu-specs/[a-z0-9-]+\.c\d+', t)
            if urls:
                return ["https://" + u if u.startswith("www.") else u for u in urls]
    except Exception:
        pass
    for inst in ("https://searx.be", "https://searx.tiekoetter.com",
                 "https://priv.au", "https://opnxng.com"):
        try:
            r = client.get(inst + "/search", params={"q": query}, timeout=15)
            got = []
            for m in re.findall(r'href="/redirect\?url=([^&"]+)', r.text):
                got.append(urllib.parse.unquote(m))
            for m in re.findall(r'href="(https?://[^"]+)"', r.text):
                if "searx" not in m and "duckduckgo" not in m:
                    got.append(m)
            if got:
                return got
        except Exception:
            continue
    try:
        r = client.get("https://www.bing.com/search", params={"q": query},
                       headers=UA, timeout=20)
        urls = [H.unescape(u) for u in re.findall(r'<a[^>]+href="(https?://[^"]+)"', r.text)
                if "bing.com" not in u and "microsoft" not in u]
    except Exception:
        pass
    return urls

def find_slug(client, name):
    for u in _ddg(client, f'site:techpowerup.com gpu-specs "{name}"'):
        m = re.search(r"techpowerup\.com/gpu-specs/([a-z0-9-]+\.c\d+)", u)
        if m:
            return m.group(1)
    return None

def _page(client, url):
    try:
        r = client.get(url, headers=UA, timeout=25, follow_redirects=True)
        t = r.text
        if not re.search(r"_0x[0-9a-f]{4,}|_getPermissionsSnapshot|Access Denied|Forbidden", t):
            txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", t, flags=re.S)
            txt = re.sub(r"<[^>]+>", " ", txt)
            txt = re.sub(r"[ \t]+", " ", txt)
            return txt
    except Exception:
        pass
    return _jina(client, url)

def _wiki_rows(client, name):
    titles = (["List_of_AMD_graphics_products"]
              if re.search(r"radeon|instinct|ryzen", name, re.I)
              else ["List_of_Nvidia_graphics_products"])
    core = name.split()[-1]
    rows = []
    for title in titles:
        for attempt in range(2):
            try:
                r = client.get("https://en.wikipedia.org/api/rest_v1/page/html/" + title,
                               headers=UA, timeout=30)
                if r.status_code == 429:
                    import time; time.sleep(4); continue
                break
            except Exception:
                return rows
        if r.status_code != 200:
            continue
        for chunk in r.text.split("<tr")[1:]:
            txt = re.sub(r"<[^>]+>", " ", chunk)
            txt = re.sub(r"\s+", " ", txt).strip()
            if core in txt and ("GB" in txt or " GiB" in txt) and len(txt) < 500:
                rows.append(txt)
            if len(rows) >= 40:
                break
    return rows

SERIES = [("rtx 50", "GeForce_RTX_50_series"), ("rtx 40", "GeForce_RTX_40_series"),
          ("rtx 30", "GeForce_RTX_30_series"), ("rtx 20", "GeForce_20_series"),
          ("rx 9", "RDNA_4"), ("rx 7", "RDNA_3"), ("rx 6", "RDNA_2"),
          ("mi300", "Instinct_(accelerator)"), ("mi250", "Instinct_(accelerator)"),
          ("v100", "Tesla_V100")]

def gather(client, name):
    """[(source, text)] best-effort, ordered by reliability."""
    out = []
    slug = find_slug(client, name)
    if slug:
        t = _page(client, f"https://www.techpowerup.com/gpu-specs/{slug}")
        if t:
            out.append((f"techpowerup.com/gpu-specs/{slug} (slug via search; TPU body may be bot-walled)", t[:40000]))
    for u in _ddg(client, f'site:videocardz.net "{name}"')[:1]:
        if "gpu" in u:
            t = _page(client, u)
            if t:
                out.append((u, t[:40000]))
    low = name.lower()
    for key, title in SERIES:
        if key in low:
            t = _page(client, "https://en.wikipedia.org/wiki/" + title)
            if t and len(t) > 2000:
                out.append((f"en.wikipedia.org/wiki/{title}", t[:60000]))
            break
    rows = _wiki_rows(client, name)
    if rows:
        out.append(("en.wikipedia.org lists", "\n".join(rows)[:30000]))
    return out

def extract(client_llm, llm_model, name, pages):
    """LLM structuring; client_llm = openai.OpenAI instance. Returns dict or None."""
    text = "\n\n===== page =====\n\n".join(f"[{s}]\n{t}" for s, t in pages)
    r = client_llm.chat.completions.create(
        model=llm_model, temperature=0, max_tokens=8000,
        messages=[{"role": "user",
                   "content": GPU_PROMPT.replace("{name!r}", json.dumps(name)) + text}])
    raw = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        g = json.loads(m.group(0))
    except Exception:
        return None
    vram = g.get("vram_gb"); bw = g.get("mem_bw_gbps")
    ok = (isinstance(vram, (int, float)) and 1 <= vram <= 256
          and isinstance(bw, (int, float)) and 10 <= bw <= 8000)
    allowed = {"PCIe", "SXM2", "SXM3", "SXM4", "SXM5", "SXM6", "OAM"}
    fmts = [f for f in (g.get("formats") or []) if f in allowed]
    g["formats"] = fmts or ["PCIe"]
    g["valid"] = ok
    return g
