let S = null;
const $ = id => document.getElementById(id);
const fmt = (v,d=1) => v==null ? "—" : Number(v).toFixed(d).replace(/\.0$/,"");

async function init(){
  S = await (await fetch("/api/state")).json();
  $("updated").textContent = "updated " + S.updated;
  fill($("model"), Object.keys(S.models));
  fill($("config"), S.configs);
  fill($("engine"), S.engines);
  const req = () => { calc(); requestRec(); };
  $("model").onchange = () => { fillTquant(); fillQuant(); req(); };
  $("engine").onchange = () => { fillQuant(); cpuNote(); req(); };
  $("config").onchange = () => { syncSxm2(); fillQuant(); calc(); };
  $("ctx").onchange = () => { fillQuant(); req(); };
  $("quant").onchange = req;
  $("tquant").onchange = req;
  $("users").oninput = () => { $("u-val").textContent = $("users").value; req(); };
  $("mints").oninput = requestRec;
  $("sys").onchange = () => { if($("sys").value) sysChanged(); else { cpuNote(); requestRec(); } };
  $("cores").oninput = () => { $("sys").value=""; cpuNote(); requestRec(); };
  $("price").oninput = calc;
  $("sxm2extra").oninput = () => { sxm2Touched = true; calc(); };
  $("ramgb").oninput = () => { $("sys").value=""; req(); };
  $("nvmegb").oninput = () => { $("sys").value=""; req(); };
  $("btn-card").onclick = fetchCard;
  $("btn-gpu").onclick = gpuLookup;
  $("btn-gputext").onclick = gpuFromText;
  $("gpuname").oninput = () => { gpuCfg(); fillQuant(); calc(); };
  ["ncards","fmt"].forEach(id => $(id).onchange = () => { syncSxm2(); calc(); });
  $("btn-sync").onclick = doSync;
  fillQuant();
  fillTquant();
  fillGpus();
  gpuCfg();
  fillSys();
  syncSxm2();
  calc();
  requestRec();
}

function fillSys(){
  $("sys").innerHTML = '<option value="">custom</option>' +
    Object.keys(S.systems||{}).map(k=>`<option>${k}</option>`).join("");
  $("sys").value = "2x V100 server (VFIO VM)";
  sysChanged();
}
function sysChanged(){
  const s = (S.systems||{})[$("sys").value];
  if(s){ $("cores").value=s.cores; $("ramgb").value=s.ram_gb; $("nvmegb").value=s.nvme_gb; }
  cpuNote(); requestRec();
}
function cpuNote(){
  const req = (S.cpu_req||{})[$("engine").value];
  const c = +$("cores").value;
  $("cpunote").textContent = req
    ? (c < req ? `⚠ ${$("engine").value} wants ≥${req} cores (tokenization / n-gram / mmap I/O) — ${c} cores will bottleneck decode`
               : `✓ ${c} cores ≥ ${req} required by ${$("engine").value}`)
    : "";
}
let RECS = [];
async function requestRec(){
  const payload = {model:$("model").value, engine:$("engine").value,
    quant:$("quant").value||null, users:+$("users").value, ctx_k:+$("ctx").value,
    min_tps:+$("mints").value||0, ram_gb:+$("ramgb").value, nvme_gb:+$("nvmegb").value,
    table_variant:$("tquant").value};
  let j;
  try {
    j = await (await fetch("/api/recommend",{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})).json();
  } catch(e){ return; }
  RECS = j.rows || [];
  renderRecs(payload.min_tps);
}
function renderRecs(minTps){
  const tb = $("recs");
  if(!RECS.length){ tb.innerHTML = "<tr><td>no candidates</td></tr>"; return; }
  tb.innerHTML =
    "<tr class='h'><th></th><th>GPU</th><th>cards · format</th><th>VRAM</th>" +
    `<th>ceiling t/s/user</th><th>placement GB</th><th>GPU cost</th></tr>` +
    RECS.map((r,i)=>`<tr class="rec${r.feasible&&r.meets&&i===0?" best":""}" data-i="${i}">
      <td>${!r.feasible ? '<span class="badge x">✗</span>'
          : r.meets ? `<span class="badge ok">✓ ≥${minTps}</span>`
          : '<span class="badge e">below target</span>'}</td>
      <td><b>${r.gpu}</b></td>
      <td class="mono">${r.cards}× ${r.format}</td>
      <td class="mono">${r.vram_total}</td>
      <td class="mono" title="${(r.fails||[]).join("; ")||""}">${r.ceiling ?? "—"}${!r.feasible&&r.fails&&r.fails[0]?" ⚠":""}</td>
      <td class="mono">${r.placement}</td>
      <td class="mono">${r.cost ? "$"+Math.round(r.cost).toLocaleString() : "n/a"}</td>
    </tr>`).join("");
  tb.querySelectorAll("tr[data-i]").forEach(tr => tr.onclick = () => applyRec(+tr.dataset.i));
}
function applyRec(i){
  const r = RECS[i];
  if(!r) return;
  $("gpuname").value = r.key;
  gpuCfg();
  $("ncards").value = String(r.cards);
  const f = $("fmt");
  if([...f.options].some(o => o.value === r.format)) f.value = r.format;
  if(r.price_each) $("price").value = r.price_each;
  calc();
  $("results").scrollIntoView({behavior:"smooth"});
}

function fillGpus(){
  $("gpulist").innerHTML = Object.keys(S.gpus||{}).map(k=>`<option>${k}</option>`).join("");
  if(!$("gpuname").value) $("gpuname").value = "tesla v100 32gb";
}
function gpuCfg(){
  const g = (S.gpus||{})[$("gpuname").value.trim().toLowerCase()];
  const fmtSel = $("fmt");
  if(g){
    const fmts = g.formats && g.formats.length ? g.formats : ["PCIe"];
    const prev = fmtSel.value;
    fmtSel.innerHTML = fmts.map(f=>`<option>${f}</option>`).join("");
    fmtSel.value = fmts.includes(prev) ? prev
                 : (fmts.includes("PCIe") ? "PCIe" : fmts[0]);
    $("gpuchip").textContent = `${g.name}: ${g.vram_gb} GB ${g.memory_type||""} @ ${g.mem_bw_gbps} GB/s · ${g.bus||""} · ${fmts.join("/")} · ${g.arch||""} · TDP ${g.tdp_w||"?"} W${g.msrp_usd?` · MSRP $${g.msrp_usd}`:""} · sources: ${(g.sources||[]).join(", ")}`;
  } else {
    fmtSel.innerHTML = "<option>PCIe</option>";
    $("gpuchip").textContent = $("gpuname").value.trim()
      ? "unknown GPU — press Lookup specs" : "pick a GPU model";
  }
  syncSxm2();
  return g || null;
}
function currentCfg(){
  const g = (S.gpus||{})[$("gpuname").value.trim().toLowerCase()];
  if(!g) return $("config").value;
  return `${$("ncards").value}x ${$("fmt").value} ${g.vram_gb}`;
}
async function gpuLookup(){
  const name = $("gpuname").value.trim();
  if(!name) return;
  $("gpuchip").textContent = "TechPowerUp lookup (LLM extraction, ~1-2 min)…";
  let j;
  try {
    j = await (await fetch("/api/gpu-lookup",{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify({name})})).json();
  } catch(e){ $("gpuchip").textContent = "lookup unreachable: "+e; return; }
  if(j.error){ $("gpuchip").textContent = "lookup failed: "+j.error
      +" — TPU blocks headless clients; paste the page text below."; return; }
  S.gpus[name.toLowerCase()] = j.gpu;
  fillGpus();
  $("gpuname").value = name;
  gpuCfg();
  calc();
}
async function gpuFromText(){
  const name = $("gpuname").value.trim(), text = $("gputext").value;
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
  fillGpus();
  gpuCfg();
  calc();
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

let sxm2Touched = false;
function syncSxm2(){
  const cfg = currentCfg();
  const sxm2 = /SXM|OAM/.test(cfg);
  $("sxm2box").style.display = sxm2 ? "" : "none";
  if (sxm2 && !sxm2Touched)
    $("sxm2extra").value = cfg.startsWith("4x") ? 560 : 280;
}

function cellsFor(model, engine, config){
  const m = S.models[model];
  return m.cells.filter(c=>c.engine===engine && c.config===config);
}

function fillQuant(){
  const model = $("model").value, eng = $("engine").value;
  const g = (S.gpus||{})[$("gpuname").value.trim().toLowerCase()];
  const cells = g ? S.models[model].cells.filter(c=>c.engine===eng)
                  : cellsFor(model, eng, $("config").value);
  const qs = [...new Set(cells.map(c=>c.quant).filter(q=>q && q!=="-"))];
  const sel = $("quant"), prev = sel.value;
  sel.innerHTML = qs.length ? qs.map(q=>`<option>${q}</option>`).join("")
    : "<option value=''>—</option>";
  if (qs.includes(prev)) sel.value = prev;
}

function fill(sel, opts){
  sel.innerHTML = opts.map(o=>`<option>${o}</option>`).join("");
}

function cell(){
  const m = S.models[$("model").value];
  return m.cells.find(c=>c.engine===$("engine").value && c.config===currentCfg());
}

async function calc(){
  const g = gpuCfg();
  const cfg = currentCfg();
  const payload = {model:$("model").value, config:cfg,
    gpu_name: g ? $("gpuname").value.trim() : null,
    engine:$("engine").value, quant:$("quant").value||null,
    users:+$("users").value, gpu_price:+$("price").value, ctx_k:+$("ctx").value,
    ram_gb:+$("ramgb").value, nvme_gb:+$("nvmegb").value,
    sxm2_extra:/SXM|OAM/.test(cfg) ? +$("sxm2extra").value : 0,
    table_variant:$("tquant").value};
  const r = await (await fetch("/api/calc",{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})).json();
  const m = S.models[$("model").value];
  $("packline").innerHTML = `<b>${r.engine} · ${r.config}:</b> ${m.packs[r.engine]||""}`;
  set("r-tps", r.tps_per_user, fmt(r.tps_per_user));
  set("r-total", r.tps_total, fmt(r.tps_total));
  set("r-ram", r.ram_gb, r.ram_gb==null?null:fmt(r.ram_gb)+" GB");
  set("r-dollar", r.tps_per_1k, r.tps_per_1k==null?null:fmt(r.tps_per_1k)+" t/s");
  set("r-pu50", r.usd_per_user_at_50, r.usd_per_user_at_50==null?null:"$"+fmt(r.usd_per_user_at_50,0));
  const v = $("verdict");
  v.className = "verdict" + (r.status==="x" ? " x" : "");
  v.textContent = r.verdict || (r.interp ?
    `${fmt(r.tps_per_user)} t/s per user at ${payload.users} user(s) — ${r.interp}` : "");
  $("m-quant").textContent = r.quant ? "quant: "+r.quant : "quant: —";
  $("m-ctx").textContent = r.ctx_k ? "ctx: "+r.ctx_k+"K" : "";
  $("m-vram").textContent = r.vram_gb ? "VRAM pool: "+r.vram_gb+" GB" : "";
  $("m-maxu").textContent = r.max_users ? "max users: "+r.max_users : "";
  $("m-interp").innerHTML = badge(r.interp || r.status);
  $("anchors").textContent = (r.anchors||[]).map(a=>`${a.u}u=${a.tps}`).join("  ·  ");
  const ph = r.physics;
  const SEG = {w:"weights",kv:"KV cache",mtp:"MTP/graphs",act:"activations",
               tier:"RAM expert tier",res:"engine reserve",os:"OS / RAM keep",
               ple:"PLE in RAM",table:"streamed table",spill:"NVMe spill"};
  $("legend").innerHTML = Object.entries(SEG).map(([k,l]) =>
    `<span class="chip"><i class="sw seg-${k}"></i>${l}</span>`).join("");
  const pl = $("pools");
  pl.querySelectorAll(".poolrow").forEach(e=>e.remove());
  pl.insertAdjacentHTML("beforeend", (ph && ph.pools) ?
    (ph.kv_derivation ? `<div class="poolrow"><div class="poolname">KV derived</div><div class="poolparts" style="grid-area:bar;grid-row:1">${ph.kv_derivation}</div></div>` : "") +
    (r.table_used ? `<div class="poolrow"><div class="poolname">Table</div><div class="poolparts" style="grid-area:bar;grid-row:1">${r.table_used} (HF header scan; sizes are exact on-disk bytes)</div></div>` : "") +
    ph.pools.map(p=>{
    const over = p.used > p.max;
    return `<div class="poolrow"><div class="poolname">${p.name}</div>` +
      `<div class="poolbar">` +
      p.segments.filter(s=>s.gb>0.01).map(s=>
        `<div class="seg seg-${s.cls}" style="width:${Math.min(100,100*s.gb/p.max)}%" title="${s.label} ${s.gb} GB"></div>`).join("") +
      `<span class="poolnum mono${over?' over':''}">${p.used} / ${p.max} GB · ${p.pct}%</span></div>` +
      `<div class="poolparts">${p.parts}</div></div>`;
  }).join("") : "");
  $("m-ceiling").textContent = (ph ? `bandwidth ceiling: ${ph.ceiling_tps_user} t/s/user (residency ${Math.round(ph.resident_frac*100)}%) · max users by KV: ${ph.max_users_kv}` : "") + (r.box_cost ? ` · box cost: $${fmt(r.box_cost,0)}${r.sxm2_extra?` (incl. carrier+cooling $${fmt(r.sxm2_extra,0)})`:""}` : "");
  $("physics").innerHTML = ph ? [
    ...(ph.ok||[]).map(s=>`<div class="p-ok">✓ ${s}</div>`),
    ...(ph.warns||[]).map(s=>`<div class="p-warn">⚠ ${s}</div>`),
    ...(ph.fails||[]).map(s=>`<div class="p-fail">✗ ${s}</div>`),
    `<div class="p-note">${ph.assumptions}</div>`].join("") : "";
  const mx = $("matrix");
  let mhtml = "";
  if(r.baseline){
    const b = r.baseline, f = b.floors;
    mhtml += `<div class="mx-baseline mono"><b>Architecture floor (engine-agnostic):</b> weights ${b.weights_gb} GB · KV ${b.kv_gb_user} GB/user @${payload.ctx_k}K = ${b.kv_gb_total} GB · table ${b.table_gb} GB · pools VRAM ${b.pools.vram} + RAM ${b.pools.ram} + NVMe ${b.pools.nvme} GB → ${f.all_vram ? "fits fully in VRAM" : f.vram_ram ? "needs RAM tier" : f.vram_ram_ssd ? "needs SSD streaming" : "EXCEEDS ALL POOLS"}</div>`;
  }
  mhtml += (r.matrix||[]).map(m=>{
    const icon = {x:"✗",spill:"⛔",tier:"⚠",resident:"✓"}[m.cls]||"·";
    const detail = m.fails.length ? "✗ "+m.fails.join("; ")
                 : m.warns.length ? "⚠ "+m.warns.join("; ") : m.notes;
    return `<div class="mxrow ${m.cls}${m.engine===payload.engine?" sel":""}">`+
      `<div class="mxname">${icon} ${m.engine}</div>`+
      `<div class="mxstate mono">${m.state} · ${m.placement} · KV ${m.kv_gb} GB · ceiling ${m.ceiling} t/s/user</div>`+
      `<div class="mxnotes">${detail}</div></div>`;
  }).join("");
  mx.innerHTML = mhtml;
  $("src").textContent = r.src || "no published source for this cell";
  $("formula").textContent = r.formula ? r.formula + (r.decay_exponent!=null?`, alpha=${r.decay_exponent}`:"") : "";
}

function set(id, raw, text){
  const el = $(id);
  el.textContent = text ?? "—";
  el.classList.toggle("bad", raw==null || raw===0);
}

function badge(st){
  const map = {m:"measured",e:"estimate",measured:"measured",interpolated:"interpolated",
    extrapolated:"extrapolated",x:"structural fail","-":"no data",flat:"flat"};
  const cls = {measured:"m",m:"m",estimate:"e",e:"e",interpolated:"i",flat:"i",
    extrapolated:"e",x:"x","-":""}[st] ?? "";
  if(!st || st==="-") return "";
  return `<span class="badge ${cls}">${map[st]||st}</span>`;
}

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
  box.innerHTML = "<p>Refetching engine READMEs → LLM extraction (hy4-flash-free) → SQLite upsert…</p>";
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
}

init();
