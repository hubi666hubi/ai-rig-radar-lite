#!/usr/bin/env python3
"""
Data Oracle Labs — AI Rig Radar 2027 Local MCP Server (v5.1)
Zero-dependency pure Python 3 stdio JSON-RPC 2.0 server.
Compatible with Claude Code, Cursor, Windsurf, Cline, and any MCP client.

Reads:
  - ../web_showcase_v5/public/data.json
  - ../web_showcase_v5/public/live_diff_teaser.json
  - ../web_showcase_v5/public/live_diff_details.json

Tools:
  1. check_vram_fit(model_query, rig_id, quant, context_k)
  2. compare_rigs(rig_a, rig_b, quant)
  3. openrouter_arbitrage(mode="free"|"cheapest"|"diff")
  4. generate_cli_command(model_query, rig_id, quant, runtime="llamacpp"|"ollama"|"vllm"|"mlx")
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

PUBLIC_DIR = Path(__file__).resolve().parent.parent / "web_showcase_v5" / "public"
DATA_PATH = PUBLIC_DIR / "data.json"
TEASER_PATH = PUBLIC_DIR / "live_diff_teaser.json"
DETAILS_PATH = PUBLIC_DIR / "live_diff_details.json"

VERDICT_RANK = {
    "FULL_GPU_FAST": 5,
    "TIGHT_GPU": 4,
    "HYBRID_OFFLOAD": 3,
    "CPU_ONLY": 2,
    "OOM": 1,
}

KV_BYTES_MULT = {"FP16": 1.0, "Q8_0": 0.5, "Q4_0": 0.25}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_kv_cache_gb(model: dict[str, Any], ctx_len: int, kv_quant: str = "Q8_0") -> float:
    mult = KV_BYTES_MULT.get(kv_quant, 0.5)
    if model.get("kv_bytes_per_tok_fp16"):
        base_bytes = float(model["kv_bytes_per_tok_fp16"]) * float(ctx_len) * mult
    else:
        kv_layers = int(model.get("kv_layers") or model.get("layers") or 32)
        kv_heads = int(model.get("kv_heads") or 8)
        head_dim = int(model.get("head_dim") or 128)
        # 2 (K+V) * 2 bytes (FP16) * kv_layers * kv_heads * head_dim * ctx_len
        base_bytes = 4.0 * kv_layers * kv_heads * head_dim * ctx_len * mult
    fixed_gb = float(model.get("fixed_state_gb") or 0.0)
    return (base_bytes / (1024 ** 3)) + fixed_gb


def evaluate_fit(
    model: dict[str, Any],
    quant_name: str,
    quants: dict[str, Any],
    hw: dict[str, Any],
    context_len: int,
    kv_quant: str = "Q8_0",
) -> dict[str, Any]:
    q_info = quants.get(quant_name) or quants["Q4_K_M"]
    bpw = float(q_info["bpw"])
    total_b = float(model["total_params_b"])
    active_b = float(model.get("active_params_b") or total_b)
    weights_gb = (total_b * (bpw / 8.0)) * 1.06
    active_weights_gb = (active_b * (bpw / 8.0)) * 1.06
    kv_gb = compute_kv_cache_gb(model, context_len, kv_quant)
    overhead_gb = 0.75
    total_req_gb = weights_gb + kv_gb + overhead_gb

    vram_total = float(hw.get("vram_total_gb") or 0.0)
    os_res = float(hw.get("os_reserve_gb") or 0.0)
    usable_vram = max(1.0, vram_total - os_res)
    unified = bool(hw.get("unified_memory"))
    sys_ram = float(hw.get("ram_total_gb") or 0.0)
    bw_gbs = float(hw.get("est_bandwidth_gbs") or 200.0)
    decode_read_gb = max(0.25, active_weights_gb + kv_gb * 0.65)

    if total_req_gb <= usable_vram * 0.88:
        verdict = "FULL_GPU_FAST"
        offload_pct = 100.0
        est_tps = (bw_gbs * 0.72) / decode_read_gb
    elif total_req_gb <= usable_vram * 0.985:
        verdict = "TIGHT_GPU"
        offload_pct = 100.0
        est_tps = (bw_gbs * 0.58) / decode_read_gb
    elif not unified and total_req_gb <= usable_vram + sys_ram * 0.72:
        verdict = "HYBRID_OFFLOAD"
        offload_pct = max(5.0, min(95.0, (usable_vram / total_req_gb) * 100.0))
        eff_bw = bw_gbs * (offload_pct / 100.0) * 0.25 + 45.0 * (1.0 - offload_pct / 100.0)
        est_tps = max(1.2, eff_bw / decode_read_gb)
    else:
        verdict = "OOM"
        offload_pct = 0.0
        est_tps = 0.0

    return {
        "model_id": model["model_id"],
        "rig_id": hw.get("preset_id"),
        "rig_label": hw.get("preset_label"),
        "quant": quant_name,
        "context_len": context_len,
        "kv_quant": kv_quant,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "overhead_gb": round(overhead_gb, 2),
        "total_vram_gb": round(total_req_gb, 2),
        "usable_pool_gb": round(usable_vram, 2),
        "verdict": verdict,
        "gpu_offload_pct": round(offload_pct, 1),
        "est_tok_per_sec": round(est_tps, 1),
        "is_moe": bool(model.get("is_moe")),
        "total_params_b": total_b,
        "active_params_b": active_b,
        "license_type": model.get("license_type", "unknown"),
        "spec_source": model.get("spec_source", "estimated"),
    }


def find_model(data: dict[str, Any], query: str) -> dict[str, Any]:
    q = str(query or "").strip().lower()
    if not q:
        raise ValueError("model_query is required")
    models = data["models"]
    exact = [m for m in models if m["model_id"].lower() == q]
    if exact:
        return exact[0]
    sub = [m for m in models if q in m["model_id"].lower() or q in str(m.get("family", "")).lower()]
    if sub:
        return sub[0]
    raise ValueError(f"Model not found for query: {query}")


def find_rig(data: dict[str, Any], rig_id: str) -> dict[str, Any]:
    q = str(rig_id or "").strip().lower()
    presets = data["presets"]
    for p in presets:
        if p["preset_id"].lower() == q or p["preset_label"].lower() == q:
            return p
    for p in presets:
        if q in p["preset_id"].lower() or q in p["preset_label"].lower():
            return p
    raise ValueError(f"Unknown rig_id: {rig_id}. Available: {[p['preset_id'] for p in presets]}")


def tool_check_vram_fit(args: dict[str, Any]) -> dict[str, Any]:
    data = load_json(DATA_PATH)
    model = find_model(data, args.get("model_query", ""))
    rig = find_rig(data, args.get("rig_id", "rtx-5090-32g"))
    quant = str(args.get("quant") or "Q4_K_M").upper()
    if quant not in data["quants"]:
        quant = "Q4_K_M"
    ctx_k = int(args.get("context_k") or 32)
    ctx_len = max(2048, min(1048576, ctx_k * 1024))
    return evaluate_fit(model, quant, data["quants"], rig, ctx_len, "Q8_0")


def tool_compare_rigs(args: dict[str, Any]) -> dict[str, Any]:
    data = load_json(DATA_PATH)
    rig_a = find_rig(data, args.get("rig_a", "rtx-5090-32g"))
    rig_b = find_rig(data, args.get("rig_b", "mac-studio-m5-ultra-256g"))
    quant = str(args.get("quant") or "Q4_K_M").upper()
    if quant not in data["quants"]:
        quant = "Q4_K_M"
    ctx_len = 32768

    full_a = 0
    full_b = 0
    flips = []
    ratios = []
    for m in data["models"]:
        ea = evaluate_fit(m, quant, data["quants"], rig_a, ctx_len, "Q8_0")
        eb = evaluate_fit(m, quant, data["quants"], rig_b, ctx_len, "Q8_0")
        a_full = ea["verdict"] in ("FULL_GPU_FAST", "TIGHT_GPU")
        b_full = eb["verdict"] in ("FULL_GPU_FAST", "TIGHT_GPU")
        if a_full:
            full_a += 1
        if b_full:
            full_b += 1
        if b_full and not a_full:
            flips.append({
                "model_id": m["model_id"],
                "rig_a_verdict": ea["verdict"],
                "rig_b_verdict": eb["verdict"],
                "rig_b_tok_s": eb["est_tok_per_sec"],
                "total_vram_gb": eb["total_vram_gb"],
            })
        if ea["est_tok_per_sec"] > 0 and eb["est_tok_per_sec"] > 0:
            ratios.append(eb["est_tok_per_sec"] / ea["est_tok_per_sec"])

    pow_a = (float(rig_a.get("tdp_w") or 250) / 1000.0) * 8.0 * 30.0 * 0.24
    pow_b = (float(rig_b.get("tdp_w") or 250) / 1000.0) * 8.0 * 30.0 * 0.24
    return {
        "rig_a": rig_a["preset_label"],
        "rig_b": rig_b["preset_label"],
        "quant": quant,
        "context_len": ctx_len,
        "full_gpu_a": full_a,
        "full_gpu_b": full_b,
        "extra_full_gpu": full_b - full_a,
        "avg_speedup_factor": round(sum(ratios) / len(ratios), 2) if ratios else None,
        "monthly_power_usd_a": round(pow_a, 2),
        "monthly_power_usd_b": round(pow_b, 2),
        "monthly_power_delta_usd": round(pow_b - pow_a, 2),
        "fit_flip_winners": flips,
    }


def tool_openrouter_arbitrage(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode") or "free").lower()
    if mode == "diff":
        d = load_json(DETAILS_PATH)
        return {
            "mode": "diff",
            "generated_at_utc": d.get("generated_at_utc"),
            "baseline_utc": d.get("baseline_utc"),
            "headline_stats": d.get("headline_stats"),
            "diff_counts": d.get("diff_counts"),
            "deltas": d.get("deltas"),
        }
    t = load_json(TEASER_PATH)
    if mode == "cheapest":
        return {
            "mode": "cheapest",
            "generated_at_utc": t.get("generated_at_utc"),
            "headline_stats": t.get("headline_stats"),
            "cheapest_paid_models": t.get("cheapest_paid_models", []),
        }
    return {
        "mode": "free",
        "generated_at_utc": t.get("generated_at_utc"),
        "headline_stats": t.get("headline_stats"),
        "top_free_models": t.get("top_free_models", []),
    }


def tool_generate_cli_command(args: dict[str, Any]) -> dict[str, Any]:
    data = load_json(DATA_PATH)
    model = find_model(data, args.get("model_query", ""))
    rig = find_rig(data, args.get("rig_id", "mac-studio-m5-ultra-256g"))
    quant = str(args.get("quant") or "Q4_K_M").upper()
    if quant not in data["quants"]:
        quant = "Q4_K_M"
    runtime = str(args.get("runtime") or "llamacpp").lower()
    ev = evaluate_fit(model, quant, data["quants"], rig, 32768, "Q8_0")
    is_hy4 = "hy4.1-flash" in model["model_id"].lower()
    usable_gb = ev["usable_pool_gb"]
    short = model["model_id"].split("/")[-1]
    ngl = 99 if ev["verdict"] in ("FULL_GPU_FAST", "TIGHT_GPU") else max(4, round((ev["gpu_offload_pct"] / 100.0) * int(model.get("layers") or 40)))

    warnings: list[str] = []
    if is_hy4 and runtime == "vllm":
        warnings.append("Official tencent/Hy4.1-flash-INT4 requires 8x GPU in vLLM (--tensor-parallel-size 8 --enable-expert-parallel).")
    if ev["verdict"] == "OOM":
        warnings.append(f"OOM on {rig['preset_label']}: {ev['total_vram_gb']} GB required > {usable_gb} GB usable.")

    if runtime == "ollama":
        tag = model.get("ollama_tag") or f"{model['model_id']}:{quant.lower()}"
        cmd = f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_CONTEXT_LENGTH=32768 ollama run {tag}"
    elif runtime == "vllm":
        need_tp = max(1, math.ceil(ev["total_vram_gb"] / max(8.0, usable_gb * 0.9)))
        tp = 8 if is_hy4 else (1 if need_tp == 1 else 2 ** math.ceil(math.log2(need_tp)))
        repo = "tencent/Hy4.1-flash-INT4" if is_hy4 else model["model_id"]
        extra = " --enable-expert-parallel" if is_hy4 else " --trust-remote-code"
        cmd = f"vllm serve {repo} --tensor-parallel-size {tp} --max-model-len 32768 --gpu-memory-utilization 0.92{extra} --port 8000"
    elif runtime == "mlx":
        bits = "8bit" if quant == "Q8_0" else "4bit"
        cmd = f"mlx_lm.server --model mlx-community/{short}-{bits} --max-tokens 8192 --host 127.0.0.1 --port 8080"
    else:
        repo = (model.get("ollama_tag") or "").replace("hf.co/", "") if str(model.get("ollama_tag", "")).startswith("hf.co/") else f"bartowski/{short}-GGUF"
        cpu_moe = " --cpu-moe" if (ev["verdict"] == "HYBRID_OFFLOAD" and ev["is_moe"]) else ""
        cmd = f"llama-server --hf-repo {repo} --hf-file {short}-{quant}.gguf -ngl {ngl} -c 32768 --flash-attn on -ctk q8_0 -ctv q8_0{cpu_moe} --host 127.0.0.1 --port 8080"

    return {
        "runtime": runtime,
        "command": cmd,
        "fit": ev,
        "warnings": warnings,
    }


TOOLS = [
    {
        "name": "check_vram_fit",
        "description": "Compute MoE-aware VRAM, KV-cache, fit verdict, and analytical tok/s for a catalog LLM on a hardware rig.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_query": {"type": "string", "description": "Model ID or substring (e.g. tencent/hy4.1-flash, llama-3.3-70b)."},
                "rig_id": {"type": "string", "description": "Preset rig ID (e.g. rtx-5090-32g, mac-studio-m5-ultra-256g)."},
                "quant": {"type": "string", "enum": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "IQ2_XXS"]},
                "context_k": {"type": "integer", "description": "Context length in K tokens (e.g. 8, 32, 128, 1024)."},
            },
            "required": ["model_query", "rig_id"],
        },
    },
    {
        "name": "compare_rigs",
        "description": "Compare two hardware presets across all 37 catalog models (extra FULL GPU models, speedup factor, power delta, fit-flip winners).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rig_a": {"type": "string", "description": "Baseline rig preset ID."},
                "rig_b": {"type": "string", "description": "Challenger rig preset ID."},
                "quant": {"type": "string", "enum": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "IQ2_XXS"]},
            },
            "required": ["rig_a", "rig_b"],
        },
    },
    {
        "name": "openrouter_arbitrage",
        "description": "Read OpenRouter free endpoints, cheapest paid models, or latest baseline-vs-current price diffs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["free", "cheapest", "diff"]},
            },
        },
    },
    {
        "name": "generate_cli_command",
        "description": "Generate copy-ready launch command for llama.cpp, Ollama, vLLM, or Apple MLX with fit warnings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_query": {"type": "string"},
                "rig_id": {"type": "string"},
                "quant": {"type": "string", "enum": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "IQ2_XXS"]},
                "runtime": {"type": "string", "enum": ["llamacpp", "ollama", "vllm", "mlx"]},
            },
            "required": ["model_query", "rig_id"],
        },
    },
]

HANDLERS = {
    "check_vram_fit": tool_check_vram_fit,
    "compare_rigs": tool_compare_rigs,
    "openrouter_arbitrage": tool_openrouter_arbitrage,
    "generate_cli_command": tool_generate_cli_command,
}


def send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ai-rig-radar-mcp", "version": "5.1.0"},
            },
        })
        return
    if method == "tools/list":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        return
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = HANDLERS.get(name)
        if not fn:
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            })
            return
        try:
            res = fn(args)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            })
        except Exception as exc:
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            })
        return
    if req_id is not None:
        send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        handle_request(req)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
