"""KV cache + model-shard derivation from HF config.json (no magic numbers).

Per-token KV bytes are computed from architecture fields:
  GQA + hybrid (Qwen4 / Flash-Next): count(layer_types == full_attention)
      x num_key_value_heads x head_dim x 2 (K,V) x 2 B; linear-attention
      layers keep a per-STREAM Gated-DeltaNet state (v_heads x k_dim x v_dim
      + conv taps), not per-token.
  MLA (Hy4): deepseek_sparse_attention layers x (kv_lora_rank + qk_rope_head_dim)
      x 2 B/token; sliding_attention layers are window-capped (per-stream).
  MLA (DeepSeek): kv_source_layer_ids x (head_dim + qk_rope_head_dim) x 2 B.
Config also yields shard/ngram metadata: split_ngram_parts (table shards),
ple_layer_ids / engram_layer_ids (which layers carry the table).

Anchors this reproduces: Hy4 3.6 GiB fp16 KV @262K (docs), Qwen4 ~4.2-5.8 GB
(int8 /metrics + 1Cat pools). Engram/PLE *file* sizes are release facts
(hashed slots, fp8) and stay in the curated LAYOUT table, not here.
"""

GB = 2 ** 30

def text_cfg(cfg):
    if isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict):
        return cfg["text_config"]
    return cfg or {}

def _count(lt, kind):
    return sum(1 for x in lt if x == kind)

def derive_kv(cfg):
    t = text_cfg(cfg)
    n = t.get("num_hidden_layers")
    lt = t.get("layer_types")
    if not n:
        return None
    lt = lt if isinstance(lt, list) and lt else []
    bits16 = 2  # fp16 element
    out = {"model_type": t.get("model_type"), "n_layers": n}
    if t.get("kv_lora_rank"):  # Hy4-style MLA + sliding window
        dsa = _count(lt, "deepseek_sparse_attention") or _count(lt, "full_attention") or n
        tok = dsa * (t["kv_lora_rank"] + t.get("qk_rope_head_dim", 0)) * bits16
        swa = _count(lt, "sliding_attention")
        win = t.get("sliding_window") or 512
        swa_tok = (swa * t.get("swa_num_attention_heads", t.get("num_key_value_heads", 1))
                   * (t.get("swa_qk_nope_head_dim", 0) + t.get("swa_qk_rope_head_dim", 0)
                      + t.get("swa_v_head_dim", 0)) * bits16)
        # llama.cpp allocation convention (vram-fit): sliding layers pad to
        # min(pad256(ctx), pad256(window + 512)); ctx handled in kv_gb_per_stream
        state = swa_tok * win
        out.update(bytes_per_token_fp16=tok, state_bytes_per_stream=state,
                   swa_bytes_per_token=swa_tok, sliding_window=win,
                   formula=(f"{dsa} MLA layers x (kv_lora {t['kv_lora_rank']} + rope "
                            f"{t.get('qk_rope_head_dim')}) x 2B = {tok/1024:.1f} KiB/token; "
                            f"{swa} sliding layers capped at win {win} = "
                            f"{state/1e6:.0f} MB/stream"))
    elif t.get("kv_source_layer_ids"):  # DeepSeek MLA with KV-source layers
        lay = t["kv_source_layer_ids"]
        lay = len(lay) if isinstance(lay, list) else n
        tok = lay * (t.get("head_dim", 512) + t.get("qk_rope_head_dim", 64)) * bits16
        out.update(bytes_per_token_fp16=tok, state_bytes_per_stream=0,
                   formula=f"{lay} KV-source layers x (head {t.get('head_dim',512)} + rope "
                           f"{t.get('qk_rope_head_dim',64)}) x 2B = {tok/1024:.1f} KiB/token")
    else:  # GQA, optionally hybrid with linear-attention layers
        heads = t.get("num_key_value_heads", 1)
        hd = t.get("head_dim") or (t.get("hidden_size", 0) // max(t.get("num_attention_heads", 1), 1))
        if lt and "full_attention" in lt:
            full = _count(lt, "full_attention")
        elif t.get("full_attention_interval"):
            full = -(-n // t["full_attention_interval"])
        else:
            full = n
        tok = full * heads * hd * 2 * bits16
        lin = n - full
        state = 0
        if lin and t.get("linear_num_value_heads"):
            kh, vh = t["linear_key_head_dim"], t["linear_value_head_dim"]
            nkh, nvkh = t["linear_num_key_heads"], t["linear_num_value_heads"]
            k = t.get("linear_conv_kernel_dim", 4)
            state = lin * (nvkh * vh * kh + k * (nkh * kh + nvkh * vh)) * bits16
        out.update(bytes_per_token_fp16=tok, state_bytes_per_stream=state,
                   formula=(f"{full} full-attn layers x {heads} KV heads x {hd} dim x "
                            f"2(K,V) x 2B = {tok/1024:.1f} KiB/token"
                            + (f"; {lin} GDN layers = {state/1e6:.0f} MB/stream state"
                               if state else "")))
    out["ngram_shards"] = t.get("split_ngram_parts")
    out["ple_layers"] = t.get("ple_layer_ids")
    out["engram_layers"] = t.get("engram_layer_ids")
    return out

def kv_gb_per_stream(cfg, ctx_k, kv_bits):
    """GB per user at ctx_k. kv_bits: 16=fp16, 8=int8/fp8, 4=q4_0 KV
    (llama.cpp cache types: q8_0=34/32, q4_0=18/32 B per element).
    Context padded to 256 per llama.cpp allocation."""
    d = derive_kv(cfg)
    if not d:
        return None, None
    bpe = {16: 2.0, 8: 1.0, 5: 22 / 32.0, 4: 18 / 32.0}.get(int(kv_bits), 2.0)
    scale = bpe / 2.0
    tok = -(-((ctx_k or 262) * 1000) // 256) * 256   # pad256
    tok_gb = d["bytes_per_token_fp16"] * scale * tok / GB
    st = d.get("state_bytes_per_stream", 0)
    win = d.get("sliding_window")
    if win and d.get("swa_bytes_per_token"):
        cap = min(tok, -(-((win + 512) // 256)) * 256)   # pad256(window+512)
        st = d["swa_bytes_per_token"] * cap
    st_gb = st * scale / GB
    return tok_gb + st_gb, d["formula"]
