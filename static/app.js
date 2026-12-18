let S = null;
const $ = id => document.getElementById(id);
const fmt = (v,d=1) => v==null ? "—" : Number(v).toFixed(d).replace(/\.0$/,"");

let ENTRIES = [{gpu:"tesla v100 32gb", cards:2, fmt:"PCIe", price:900}];

async function init(){
  S = await (await fetch("/api/state")).json();
  $("updated").textContent = "updated " + S.updated;
  fill($("model"), Object.keys(S.models));
  fill($("engine"), S.engines);
  fillDatalist();
  $("model").onchange = () => { fillTquant(); fillQuant(); calcAll(); };
  $("engine").onchange = () => { fillQuant(); cpuNote(); calcAll(); };
  $("quant").onchange = calcAll;
  $("tquant").onchange = calcAll;
  $("ctx").onchange = calcAll;
  $("mints").oninput = calcAll;
  $("users").oninput = () => { $("u-val").textContent = $("users").value; calcAll(); };
  $("ramgb").oninput = () => { cpuNote(); calcAll(); };
  $("nvmegb").oninput = calcAll;
  $("cores").oninput = cpuNote;
  $("btn-add").onclick = addEntry;
  $("btn-card").onclick = fetchCard;
  $("btn-gputext").onclick = gpuFromText;
  $("btn-sync").onclick = doSync;
  fillTquant();
  fillQuant();
  cpuNote();
  $("legend").innerHTML = Object.entries(SEG).map(([k,l]) =>
    `<span class="chip"><i class="sw seg-${k}"></i>${l}</span>`).join("");
  renderEntries();
  calcAll();
}

/* ---------- stage 3: GPU entries ---------- */

function fillDatalist(){
  $("gpulist").innerHTML = Object.keys(S.gpus||{}).map(k=>`<option>${k}</option>`).join("");
}
function specLine(e){
  const g = S.gpus[e.gpu];
  if(e.lk) return e.lk;
  if(!g) return "not in catalog — press ⟳ to look up specs (TechPowerUp via LLM)";
  const fmts = (g.formats&&g.formats.length?g.formats:["PCIe"]).join("/");
  return `${g.vram_gb} GB ${g.memory_type||""} @ ${g.mem_bw_gbps} GB/s · ${g.arch||""} · ships ${fmts}${g.msrp_usd?` · MSRP $${g.msrp_usd}`:""}`;
}
function fmtsOf(e){
  const g = S.gpus[e.gpu];
  const fmts = g && g.formats && g.formats.length ? g.formats : ["PCIe"];
  if(!fmts.includes(e.fmt)) e.fmt = fmts.includes("PCIe") ? "PCIe" : fmts[0];
  return fmts;
}
function autoName(e){
  const g = S.gpus[e.gpu];
  return `${g ? g.name : e.gpu} · ${e.cards}× ${e.fmt}`;
}
function renderEntries(){
  $("entshead").innerHTML =
    `<span>GPU model</span><span>Cards</span><span>Format</span>` +
    `<span>$ / card</span><span>Carrier $ (SXM/OAM)</span><span>⟳</span><span></span><span>Specs</span>`;
  $("entries").innerHTML = ENTRIES.map((e,i)=>{
    const fmts = fmtsOf(e);
    const module = e.fmt !== "PCIe";
    return `<div class="entrow">
      <input list="gpulist" value="${e.gpu}" data-i="${i}" data-k="gpu" placeholder="GPU model">
      <select data-i="${i}" data-k="cards">${[1,2,4,8].map(n=>`<option ${n===e.cards?"selected":""}>${n}</option>`).join("")}</select>
      <select data-i="${i}" data-k="fmt">${fmts.map(f=>`<option ${f===e.fmt?"selected":""}>${f}</option>`).join("")}</select>
      <input type="number" value="${e.price}" min="0" step="10" data-i="${i}" data-k="price" title="$ per card">
      ${module
        ? `<input type="number" class="carrier" value="${e.carrier ?? 140*e.cards}" min="0" step="20" data-i="${i}" data-k="carrier" title="${e.fmt} carrier board + cooling, USD">`
        : `<span class="carrier"></span>`}
      <button class="ghost lk" data-lk="${i}" title="lookup specs from TechPowerUp (LLM)">⟳</button>
      ${ENTRIES.length>1?`<button class="ghost rm" data-rm="${i}" title="remove">×</button>`:`<span class="rm"></span>`}
      <div class="entspec mono">${specLine(e)}</div>
    </div>`;
  }).join("");
  $("entries").querySelectorAll("[data-i]").forEach(el=>{
    const i = +el.dataset.i, k = el.dataset.k;
    const ev = el.tagName==="SELECT" ? "change" : "input";
    el.addEventListener(ev, () => {
      ENTRIES[i][k] = (k==="price"||k==="cards"||k==="carrier") ? +el.value
                    : (k==="gpu" ? el.value.trim().toLowerCase() : el.value);
      if(k==="gpu"){ ENTRIES[i].lk = null; renderEntries(); scheduleLookup(i); }
      else if(k==="fmt") renderEntries();
      calcAll();
    });
  });
  $("entries").querySelectorAll("[data-lk]").forEach(b =>
    b.addEventListener("click", () => lookupEntry(+b.dataset.lk)));
  $("entries").querySelectorAll("[data-rm]").forEach(b =>
    b.addEventListener("click", () => { ENTRIES.splice(+b.dataset.rm,1); renderEntries(); calcAll(); }));
}
const lkTimers = {};
function scheduleLookup(i){
  clearTimeout(lkTimers[i]);
  const e = ENTRIES[i];
  if(!e || !e.gpu || S.gpus[e.gpu]) return;
  lkTimers[i] = setTimeout(() => lookupEntry(i), 1300);
}
function lookupEntry(i){
  const e = ENTRIES[i];
  if(!e || !e.gpu) return;
  clearTimeout(lkTimers[i]);
  ENTRIES[i].lk = "TechPowerUp lookup (LLM extraction, ~1-2 min)…";
  renderEntries();
  fetch("/api/gpu-lookup",{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify({name:e.gpu})})
    .then(r=>r.json()).then(j=>{
      if(j.error){ ENTRIES[i].lk = "lookup failed: " + String(j.error).slice(0,140); }
      else {
        S.gpus[e.gpu] = j.gpu;
        ENTRIES[i].lk = null;
        if(j.gpu.msrp_usd && !e.price) e.price = j.gpu.msrp_usd;
        fillDatalist();
      }
      renderEntries(); calcAll();
    }).catch(err=>{ ENTRIES[i].lk = "lookup unreachable: " + err;
                    renderEntries(); });
}
function addEntry(){
  const l = ENTRIES[ENTRIES.length-1];
  ENTRIES.push({gpu:l.gpu, cards:l.cards, fmt:l.fmt, price:l.price, carrier:l.carrier});
  renderEntries();
  calcAll();
}
function addCatalogEntry(key){
  const g = S.gpus[key];
  if(!g) return;
  const fmts = g.formats && g.formats.length ? g.formats : ["PCIe"];
  ENTRIES.push({gpu:key, cards:1, fmt:fmts.includes("PCIe")?"PCIe":fmts[0],
                price:g.msrp_usd||0});
  renderEntries();
  calcAll();
}

/* ---------- physics calls ---------- */

function calcEntry(e){
  const g = S.gpus[e.gpu];
  const vram = g ? g.vram_gb : 32;
  const payload = {model:$("model").value, config:`${e.cards}x ${e.fmt} ${vram}`,
    gpu_name:e.gpu, engine:$("engine").value, quant:$("quant").value||null,
    users:+$("users").value, gpu_price:e.price||0, ctx_k:+$("ctx").value,
    ram_gb:+$("ramgb").value, nvme_gb:+$("nvmegb").value,
    sxm2_extra: e.fmt!=="PCIe" ? (e.carrier != null ? e.carrier : 140*e.cards) : 0,
    table_variant:$("tquant").value};
  return fetch("/api/calc",{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})
    .then(r=>r.json()).catch(err=>({error:String(err)}));
}
async function calcAll(){
  $("gpuResults").innerHTML = ENTRIES.map((e,i)=>
    `<article class="ent" id="ent${i}"><h3>${e.gpu} · ${e.cards}× ${e.fmt}</h3><p class="sub2">computing…</p></article>`).join("");
  const rs = await Promise.all(ENTRIES.map(calcEntry));
  rs.forEach((r,i)=>renderEnt(i,r));
}

function clsFor(v, target){
  if(v==null || !target) return "";
  const r = v/target;
  return r>=1 ? "good" : r>=0.7 ? "mid" : r>=0.4 ? "low" : "bad2";
}

function renderEnt(i,r){
  const el = $("ent"+i);
  const e = ENTRIES[i];
  const target = +$("mints").value || 0;
  if(r.error){ el.innerHTML = `<h3>${e.gpu} · ${e.cards}× ${e.fmt}</h3><p class="p-fail">${r.error}</p>`; return; }
  const ceil = r.physics ? r.physics.ceiling_tps_user : null;
  const meas = r.tps_per_user;
  const v = meas != null ? meas : ceil;
  const est = meas == null && ceil != null;
  const cls = clsFor(v, target);
  const badgeKind = r.interp || (est ? "estimate" : r.status);
  const packs = (S.models[$("model").value].packs||{})[r.engine] || "";
  const ph = r.physics;
  const poolHtml = (ph && ph.pools) ?
    (ph.kv_derivation ? `<div class="poolrow"><div class="poolname">KV derived</div><div class="poolparts" style="grid-area:bar;grid-row:1">${ph.kv_derivation}</div></div>` : "") +
    (r.table_used ? `<div class="poolrow"><div class="poolname">Table</div><div class="poolparts" style="grid-area:bar;grid-row:1">${r.table_used} (HF header scan; exact on-disk bytes)</div></div>` : "") +
    ph.pools.map(p=>{
      const over = p.used > p.max;
      return `<div class="poolrow"><div class="poolname">${p.name}</div><div class="poolbar">` +
        p.segments.filter(s=>s.gb>0.01).map(s=>
          `<div class="seg seg-${s.cls}" style="width:${Math.min(100,100*s.gb/p.max)}%" title="${s.label} ${s.gb} GB"></div>`).join("") +
        `<span class="poolnum mono${over?' over':''}">${p.used} / ${p.max} GB · ${p.pct}%</span></div>` +
        `<div class="poolparts">${p.parts}</div></div>`;
    }).join("") : "";
  const mxHtml = (r.matrix||[]).map(m=>{
    const icon = {x:"✗",spill:"⛔",tier:"⚠",resident:"✓"}[m.cls]||"·";
    const detail = m.fails.length ? "✗ "+m.fails.join("; ")
                 : m.warns.length ? "⚠ "+m.warns.join("; ") : m.notes;
    return `<div class="mxrow ${m.cls}${m.engine===r.engine?" sel":""}">`+
      `<div class="mxname">${icon} ${m.engine}</div>`+
      `<div class="mxstate mono">${m.state} · ${m.placement} · KV ${m.kv_gb} GB · ceiling ${m.ceiling} t/s/user</div>`+
      `<div class="mxnotes">${detail}</div></div>`;
  }).join("");
  const base = r.baseline ? (()=>{ const b=r.baseline,f=b.floors;
    return `<div class="mx-baseline mono"><b>Architecture floor:</b> weights ${b.weights_gb} GB · KV ${b.kv_gb_user} GB/user @${r.ctx_k}K = ${b.kv_gb_total} GB · table ${b.table_gb} GB · pools VRAM ${b.pools.vram} + RAM ${b.pools.ram} + NVMe ${b.pools.nvme} GB → ${f.all_vram?"fits fully in VRAM":f.vram_ram?"needs RAM tier":f.vram_ram_ssd?"needs SSD streaming":"EXCEEDS ALL POOLS"}</div>`;
  })() : "";
  el.innerHTML = `
    <h3>${autoName(e)} ${badge(badgeKind)}
        <span class="sub2">${r.quant||"—"}</span></h3>
    <div class="stats">
      <div class="stat"><div class="big mono ${cls}">${fmt(v)}</div>
        <div class="lbl">decode t/s per user${est?" (est. ceiling)":""}</div></div>
      <div class="stat"><div class="big mono">${fmt(r.tps_total)}</div><div class="lbl">aggregate t/s</div></div>
      <div class="stat"><div class="big mono">${r.ram_gb==null?"—":fmt(r.ram_gb)+" GB"}</div><div class="lbl">host RAM @ ${$("users").value} users</div></div>
      <div class="stat"><div class="big mono">${r.usd_per_user_at_50==null?"—":"$"+fmt(r.usd_per_user_at_50,0)}</div><div class="lbl">$ / user @ ≥${target||50} t/s</div></div>
      <div class="stat"><div class="big mono">${r.tps_per_1k==null?"—":fmt(r.tps_per_1k)+" t/s"}</div><div class="lbl">t/s per $1,000 GPU</div></div>
    </div>
    ${r.status==="x"||r.verdict ? `<div class="verdict${r.status==="x"?" x":""}">${r.verdict||""}</div>`:""}
    <div class="meta mono">${packs?`pack: ${packs} · `:""}${ph?`ceiling ${ph.ceiling_tps_user} t/s/user · max users by KV ${ph.max_users_kv}`:""}${r.box_cost?` · box cost $${fmt(r.box_cost,0)}${r.sxm2_extra?` (incl. carrier+cooling $${fmt(r.sxm2_extra,0)})`:""}`:""}</div>
    ${poolHtml ? `<div class="pools">${poolHtml}</div>` : ""}
    <details${(r.matrix||[]).length?" open":""}><summary>Engine feasibility on this box</summary>
      <div class="matrix">${base}${mxHtml}</div></details>
    ${ph ? `<details><summary>Checks &amp; assumptions</summary><div class="physics mono">
      ${(ph.ok||[]).map(s=>`<div class="p-ok">✓ ${s}</div>`).join("")}
      ${(ph.warns||[]).map(s=>`<div class="p-warn">⚠ ${s}</div>`).join("")}
      ${(ph.fails||[]).map(s=>`<div class="p-fail">✗ ${s}</div>`).join("")}
      <div class="p-note">${ph.assumptions}</div></div></details>` : ""}
    <details><summary>Source &amp; method</summary><p class="mono">${r.src||"no published source for this cell"}</p>
      <p class="formula">${r.formula||""}${r.decay_exponent!=null?`, alpha=${r.decay_exponent}`:""}</p></details>`;
}

/* ---------- shared bits ---------- */

const SEG = {w:"weights",kv:"KV cache",mtp:"MTP/graphs",act:"activations",
             tier:"RAM expert tier",res:"engine reserve",os:"OS / RAM keep",
             ple:"PLE in RAM",table:"streamed table",spill:"NVMe spill"};

function cpuNote(){
  const req = (S.cpu_req||{})[$("engine").value];
  const c = +$("cores").value;
  $("cpunote").textContent = req
    ? (c < req ? `⚠ ${$("engine").value} wants ≥${req} cores (tokenization / n-gram / mmap I/O) — ${c} cores will bottleneck decode`
               : `✓ ${c} cores ≥ ${req} required by ${$("engine").value}`)
    : "";
}

function fillQuant(){
  const model = $("model").value, eng = $("engine").value;
  const qs = [...new Set(S.models[model].cells.filter(c=>c.engine===eng)
    .map(c=>c.quant).filter(q=>q && q!=="-"))];
  const sel = $("quant"), prev = sel.value;
  sel.innerHTML = qs.length ? qs.map(q=>`<option>${q}</option>`).join("")
    : "<option value=''>—</option>";
  if (qs.includes(prev)) sel.value = prev;
}

function fillTquant(){
  const m = $("model").value;
  const t = (S.tables||{})[m] || {};
  const opts = ["pack"];
  const sel = $("tquant");
  for (const dt of ["BF16","F16","F32","F8_E4M3","F8_E8M0","I8"])
    if (t[dt]) opts.push(dt);
  const prev = sel.value;
  sel.innerHTML = opts.map(o => o==="pack"
    ? `<option value="pack">pack (compressed)</option>`
    : `<option value="${o}">${o} HF · ${t[o].gb} GB ×${t[o].shards}</option>`).join("");
  const d = (S.table_defaults||{})[m] || "pack";
  sel.value = opts.includes(prev) ? prev : (opts.includes(d) ? d : "pack");
}

function fill(sel, opts){
  sel.innerHTML = opts.map(o=>`<option>${o}</option>`).join("");
}

function badge(st){
  const map = {m:"measured · verified",measured:"measured · verified",
    interpolated:"interpolated · verified",extrapolated:"extrapolated · verified",
    e:"estimated · unverified",estimate:"estimated · unverified",
    x:"structural fail","-":"no data",flat:"flat · verified"};
  const cls = {measured:"m",m:"m",estimate:"e",e:"e",interpolated:"i",flat:"i",
    extrapolated:"e",x:"x","-":"",no_data:""}[st] ?? "";
  if(!st || st==="-") return "";
  return `<span class="badge ${cls}">${map[st]||st}</span>`;
}

/* ---------- GPU lookup / paste ---------- */

async function gpuFromText(){
  const name = ($("pastename").value || "").trim(), text = $("gputext").value;
  if(!name || text.length < 200){ $("gpuchip").textContent = "Enter GPU name + paste page text first."; return; }
  $("gpuchip").textContent = "LLM extraction from pasted text…";
  let j;
  try {
    j = await (await fetch("/api/gpu-text",{method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({name, text})})).json();
  } catch(e){ $("gpuchip").textContent = "extract unreachable: "+e; return; }
  if(j.error){ $("gpuchip").textContent = "extract failed: "+j.error; return; }
  S.gpus[name.toLowerCase()] = j.gpu;
  fillDatalist();
  $("gpuchip").textContent = `added ${j.gpu.name}: ${j.gpu.vram_gb} GB @ ${j.gpu.mem_bw_gbps} GB/s — entry created below`;
  addCatalogEntry(name.toLowerCase());
}

/* ---------- HF card + sync ---------- */

async function fetchCard(){
  const box = $("card");
  box.textContent = "fetching…";
  const r = await fetch("/api/model-card?repo="+encodeURIComponent($("repo").value));
  const j = await r.json();
  if(j.error){ box.textContent = j.error; return; }
  const bits = [];
  if(j.arch) bits.push(`arch: ${j.arch.join(",")}`);
  if(j.params_b) bits.push(`params: ${j.params_b}B`);
  if(j.context_length) bits.push(j.context_length);
  if(j.model_name) bits.push(j.model_name);
  if(j.base_model) bits.push(j.base_model);
  let html = `<div class="mono">${j.id} · ${bits.map(b=>b.replace(/^.*?:\s*/,"")).join(" · ")}</div>`;
  if(j.kv_derivation){
    const d = j.kv_derivation;
    html += `<div class="mono">KV: ${(d.bytes_per_token_fp16/1024).toFixed(1)} KiB/token fp16 = ${d.formula}` +
      (d.ngram_shards ? ` · ngram table shards: ${d.ngram_shards}` : "") +
      (d.ple_layers ? ` · PLE/engram layers: ${d.ple_layers.join(",")}` : "") + `</div>`;
  }
  if(j.gguf_files && j.gguf_files.length){
    html += `<div class="mono">${j.gguf_files.length} GGUF files: ` +
      j.gguf_files.slice(0,6).map(f=>f.split("/").pop()).join(", ") +
      (j.gguf_files.length>6 ? " …" : "") + "</div>";
  }
  box.innerHTML = html;
}

async function doSync(){
  const box = $("syncbox");
  box.innerHTML = "<p>Refetching engine READMEs → LLM extraction → SQLite upsert…</p>";
  let j;
  try { j = await (await fetch("/api/sync",{method:"POST"})).json(); }
  catch(e){ box.innerHTML = "<p>sync unreachable: "+e+"</p>"; return; }
  if(j.error){ box.innerHTML = "<p>"+j.error+"</p>"; return; }
  box.innerHTML = `<h2 style="font-size:1.1rem">Sync — ${j.model_used} → database (${j.db_rows} rows total)</h2>` +
    j.results.map(res=>`<div class="sync-item"><h3>${res.engine}: ${res.ok?`accepted ${res.accepted}, rejected ${res.rejected}`:"FAILED "+res.error}</h3></div>`).join("") +
    `<button class="ghost" id="btn-rows">Show database rows</button><div id="rowlist"></div>`;
  $("btn-rows").onclick = async () => {
    const d = await (await fetch("/api/rows")).json();
    $("rowlist").innerHTML = d.rows.map(r=>
      `<div class="cand">${r.origin.padEnd(4)} ${r.model} · ${r.engine} · ${r.quant} · ${r.gpus}x${r.gbm} ${r.interconnect} · ${r.users}u · ${r.tps} t/s · ${r.ctx_k}K · ${r.measured?"measured":"est"}</div>`).join("");
  };
  S = await (await fetch("/api/state")).json();
  fillQuant(); renderEntries(); calcAll();
}

init();
