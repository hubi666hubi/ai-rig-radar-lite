# AI Rig Radar 2027 — LITE Sample v4.0 (Data Oracle Labs)

Free, MIT-licensed sample slice from **AI Rig Radar 2027**: a local LLM hardware compatibility, MoE active-parameter, GQA KV-cache, and quantization matrix in DuckDB-ready CSV format.

> **This repo is the free v4.0 LITE sample (14 `VER` flagship models × 6 quantizations = 84 rows, incl. `tencent/hy4.1-flash`).**  
> Need the full **37-model / 222-row matrix** (14 `VER` + 23 `EST`), interactive **hardware auto-scanner + upgrade simulator** (`RTX 4090`, `RTX 5090`, `Strix Halo 128 GB`, `Mac mini M5 Pro 64 GB`, `M5 Ultra 96/256/512 GB`), local **Cyber-HUD**, and **CSV/JSONL/DuckDB** exports? *(Note: the Gumroad `$0+` LITE download currently bundles the prior 13 `VER` / 78-row baseline; this GitHub/HF v4.0 CSV adds `tencent/hy4.1-flash`.)*  
> **Try the live calculator -> [AI Rig Radar 2027 Interactive Showcase](https://data-oracle-labs-radar.hubi666hubi.workers.dev/?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_lite)**  
> **Get it on Gumroad -> [Free LITE (`$0+`)](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-lite?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_lite) · [Core (`$29`)](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-core?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_core) · [Explore Pro Bundle (`$79`)](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-pro?utm_source=github&utm_medium=readme&utm_campaign=lite_to_pro)**

The LITE download and raw GitHub/Hugging Face CSVs use the same 84-row sample: 14 models labelled VER × 6 quantizations, including tencent/hy4.1-flash. The Hugging Face Dataset Viewer currently shows 78 rows for rig_radar_lite and 18 for openrouter_free; use the raw CSV until the Viewer refresh is confirmed.
---

## Transparency & Honesty Labels

Every model and hardware preset in AI Rig Radar 2027 carries an explicit data-provenance label so you never confuse confirmed architecture specs with modeled estimates:

- **`VER` (`spec_source = "verified"`):** Architecture counts (total/active parameters, layers, KV heads, head dimensions, context window, license) cross-checked against public model releases/specs. **All 14 models / 84 rows in this v4.0 LITE CSV are `VER`.**
- **`EST` (`spec_source = "estimated"`):** Legacy baseline or projected specs included in the full Core/Pro dataset and simulator (e.g., `mac-studio-m5-ultra-192g` is flagged `EST` because official Apple M5 Ultra ships in `96 / 256 / 512 GB`).
- **Speed metric disclaimer:** `est_tok_per_sec` is a **modeled roofline estimate** derived from memory bandwidth divided by active decode weight bytes (`active_params_b`), with offload penalties for hybrid GPU+RAM execution. Real wall-clock throughput varies by backend (`llama.cpp`, `MLX`, `vLLM`, `Ollama`), batch size, prompt length, and thermal limits.

---

## Snapshot Summary (`ai_rig_radar_sample.csv`)

- **Rows:** 84 (14 verified flagship models × 6 quantizations: `IQ2_XXS`, `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`)
- **Models included (all `VER`, 10 MoE + 4 Dense):** `gpt-oss-20b`, `gpt-oss-120b`, `gemma-4-12b`, `gemma-4-26b-a4b`, `gemma-4-31b`, `qwen3.8-27b`, `qwen3.8-flash-next`, `qwen3-30b-a3b`, `qwen3-235b-a22b`, `llama-4-scout`, `deepseek-v4-flash`, `glm-5.3-flash`, `muse-glimmer-1.5-30b`, `tencent/hy4.1-flash`
- **Reference profile used to pre-compute CSV columns:** Simulated 32 GB VRAM GPU baseline (RTX 5090-class, ~1,290 GB/s effective bandwidth), `context_len = 8192`, `kv_quant = FP16`. (The full tool dynamically recomputes footprints for your real GPU/RAM, arbitrary context lengths, and `Q8_0` / `FP16` KV cache.)
- **Latest OpenRouter Live Snapshot #2 (`2026-12-27T09:23:56Z`):** **496** total endpoints across **67** providers (**18** free `$0/$0`, **200** open-weight; `+1` new vs snapshot #1: `meta/muse-glimmer-1.5:tee`). Full free-endpoint CSV is published in the companion [Hugging Face dataset](https://huggingface.co/datasets/horus73/ai-rig-radar-lite).

### Highlight: 2026 Memory Capacity vs. Bandwidth Trade-Off (`Q4_K_M`, 32K ctx, `Q8_0` KV)

Modeled numbers computed directly by `ai_rig_radar_2027.py` (all 10 models below are `VER`):

| Model (Total / Active) | Req. Memory | RTX 5090 32 GB (1,792 GB/s, 575 W, ~$1,999 `VER`) | Strix Halo 128 GB (256 GB/s, 120 W, ~$2,199 `VER`*) | M5 Ultra 256 GB (1,229 GB/s, 270 W `VER`) |
| :--- | :---: | :---: | :---: | :---: |
| `gpt-oss-20b` (21B / 3.6B MoE) | 14.67 GB | **485.2 tok/s** (100% GPU) | 67.4 tok/s (100% unified) | 323.5 tok/s (100% unified) |
| `gemma-4-26b-a4b` (25.2B / 3.8B MoE) | 17.30 GB | **465.5 tok/s** (100% GPU) | 64.6 tok/s (100% unified) | 310.3 tok/s (100% unified) |
| `qwen3.8-27b` (27B Dense) | 19.40 GB | **72.5 tok/s** (100% GPU) | 10.1 tok/s (100% unified) | 48.3 tok/s (100% unified) |
| `muse-glimmer-1.5-30b` (29.6B Dense, Multimodal) | 20.12 GB | **67.4 tok/s** (100% GPU) | 9.4 tok/s (100% unified) | 44.9 tok/s (100% unified) |
| `llama-4-scout` (109B / 17B MoE) | 72.73 GB | 6.4 tok/s (42% hybrid) | **14.3 tok/s** (100% unified) | **68.7 tok/s** (100% unified) |
| `gpt-oss-120b` (117B / 5.1B MoE) | 76.58 GB | 20.8 tok/s (41% hybrid) | **47.4 tok/s** (100% unified) | **227.4 tok/s** (100% unified) |
| `qwen3.8-flash-next` (125B / 6B MoE) | 81.70 GB | 17.2 tok/s (38% hybrid) | **40.7 tok/s** (100% unified) | **195.5 tok/s** (100% unified) |
| `tencent/hy4.1-flash` (220.3B / 11.3B MoE) | 142.55 GB | OOM | OOM | **108.5 tok/s** (100% unified) |
| `deepseek-v4-flash` (284B / 13B MoE) | 183.61 GB | OOM (64 GB RAM host) | OOM | **93.9 tok/s** (100% unified) |
| `glm-5.3-flash` (320B / 18B MoE) | 206.92 GB | OOM (64 GB RAM host) | OOM | **67.8 tok/s** (100% unified) |

\*Strix Halo 128 GB bandwidth/specs are `VER` (256 GB/s LPDDR5X-8000 peak / ~215 GB/s real); mini-PC retail price is estimated (`~$2,199`). Note: Meta's official `muse-glimmer-1.5-30b` INT4/NVFP4 + 4-bit KV checkpoints report ~22.1/21.8 GiB at 1M ctx excluding 2.5–3.5 GiB runtime buffers (512K fits on 24 GB VRAM, or 1M with vision encoder offloaded to CPU).

New deep-dive hardware guide: **[Tencent Hy4.1 Flash MoE & VRAM Guide](https://data-oracle-labs-radar.hubi666hubi.workers.dev/compare/tencent-hy4-1-flash-moe-guide.html)** (12 sparse MLA + 30 SWA-512 layers, 220.26B total / 11.3B active, OpenRouter API `$0.035/$0.1405` per 1M).

---

## Quick Start (DuckDB)

```bash
git clone https://github.com/hubi666hubi/ai-rig-radar-lite.git
cd ai-rig-radar-lite
duckdb -c ".read sample_queries.sql"
```

What `sample_queries.sql` runs:
1. **32 GB VRAM Fit Leaderboard** — models running 100% on GPU (`FULL_GPU_FAST` / `TIGHT_GPU`) ranked by modeled `est_tok_per_sec`.
2. **MoE vs. Dense Efficiency** — active parameter % vs. total footprint at `Q4_K_M`.
3. **Quantization Memory Tier Ladder** — minimum memory tier (`16 / 32 / 96 / 128 / 256 GB`) for `IQ2_XXS`, `Q3_K_M`, `Q4_K_M`, and `Q8_0`.

---

## Files Included

| File | Description |
| :--- | :--- |
| `ai_rig_radar_sample.csv` | 84-row `VER` flagship matrix v4.0 (14 models × 6 quants, 30 columns, incl. `tencent/hy4.1-flash`) |
| `sample_queries.sql` | 3 ready-to-run DuckDB SQL queries |
| `.github/workflows/openrouter-sentinel.yml` | Scheduled 6-hour OpenRouter Sentinel GitHub Actions workflow (`workflow_dispatch` enabled) |
| `automation/sentinel_runner.py` | Zero-dependency Python 3 stdlib snapshot, price-diff & webhook alert runner |
| `automation/n8n_openrouter_alert_workflow.json` | Importable n8n workflow polling Sentinel alerts every 6h and posting to Discord |
| `mcp/ai_rig_radar_mcp.py` | Zero-dependency local stdio MCP server (4 tools for VRAM fit, rig comparison, arbitrage & CLI generation) |
| `LICENSE` | MIT License |

## Automation & MCP (v5.1)

Zero-dependency templates for continuous OpenRouter tracking and local AI coding assistant integration:

- **OpenRouter Sentinel (6h GitHub Actions):** `.github/workflows/openrouter-sentinel.yml` schedules `cron: "0 */6 * * *"` (plus manual `workflow_dispatch`) to run `automation/sentinel_runner.py --out-dir data/sentinel`, commit changed snapshots/state (`openrouter_free_latest.csv`, `sentinel_state.json`), open or comment on a `sentinel-alert` Issue on actionable changes (new `$0` models, ≥10% price drops, ≥25% hikes), and optionally ping `DISCORD_WEBHOOK_URL` / `SLACK_WEBHOOK_URL` secrets.
- **Local stdio MCP Server:** `mcp/ai_rig_radar_mcp.py` implements JSON-RPC 2.0 over stdio (protocol `2024-11-05`) with zero external packages for Claude Code, Cursor, Windsurf, and Cline. Exposes 4 tools: `check_vram_fit`, `compare_rigs`, `openrouter_arbitrage`, and `generate_cli_command` *(expects the companion Core/Pro `data.json`, `live_diff_teaser.json`, and `live_diff_details.json` files under `../web_showcase_v5/public/`)*.
- **n8n Webhook Alert Template:** `automation/n8n_openrouter_alert_workflow.json` polls the live Sentinel alerts feed (`https://data-oracle-openrouter-sentinel.hubi666hubi.workers.dev/api/alerts`) every 6 hours, filters for `actionable_count > 0`, formats a compact summary, and posts to `$env.DISCORD_WEBHOOK_URL` (no secrets stored inside the JSON).

## Live Remote Edge MCP Server (hosted v6.0.0)

The currently hosted endpoint reports version `6.0.0` with 15 embedded models and 8 hardware rigs. This is separate from the bundled Full-Stack Pro v6.0.2-rc3 release candidate; the hosted Worker has not yet been upgraded.

Connect directly from Cursor, Claude Desktop, or any remote MCP client with zero local install:

- **Endpoint:** `https://data-oracle-mcp.hubi666hubi.workers.dev/mcp`
- **Protocol:** JSON-RPC 2.0 (MCP `2024-11-05`)
- **5 live tools:** `check_vram_fit`, `compare_rigs`, `openrouter_arbitrage`, `generate_cli_command`, `validate_ksef_nip_and_totals`

```json
{
  "mcpServers": {
    "data-oracle-edge": {
      "url": "https://data-oracle-mcp.hubi666hubi.workers.dev/mcp"
    }
  }
}
```

## Full Edition & Product Ladder

- **Interactive Browser Showcase (Live):** Hardware auto-sizing calculator & matrix preview ([data-oracle-labs-radar.hubi666hubi.workers.dev](https://data-oracle-labs-radar.hubi666hubi.workers.dev/?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_lite))
- **Tencent Hy4.1 Flash Guide (New):** Sparse MLA + Engram memory sizing breakdown ([tencent-hy4-1-flash-moe-guide.html](https://data-oracle-labs-radar.hubi666hubi.workers.dev/compare/tencent-hy4-1-flash-moe-guide.html))
- **Companion Dataset (Hugging Face):** LITE matrix + live OpenRouter free endpoints ([horus73/ai-rig-radar-lite](https://huggingface.co/datasets/horus73/ai-rig-radar-lite))
- **`$0+` Lead Magnet (Gumroad):** 13 `VER` / 78-row starter bundle + quick-start cheat sheet ([ai-rig-radar-2027-lite](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-lite?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_lite)) — *v4.0 GitHub/HF CSV adds `tencent/hy4.1-flash` (`14 VER / 84 rows`)*
- **`$29` Core:** Full 37-model / 222-row dataset (`CSV` / `JSONL` / `DuckDB`) + AI Rig Radar scanner & upgrade simulator ([ai-rig-radar-2027-core](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-core?utm_source=github&utm_medium=readme&utm_campaign=ai_rig_radar_core))
- **`$79` Pro Bundle:** Complete Data Oracle Labs suite + Shadow-Router / multi-tool utilities, now including **Full-Stack Pro v6.0.2-rc3 (release candidate)** (Docker Compose on `:8080`, Python 3.12 + SQLite WAL, 4-tab Vite HUD, new command palette (`Ctrl/Cmd+K`), deterministic KSeF NIP/VAT validator, 12-control NIS2/EU AI Act audit, and SHA-256 hash-chained ledger) ([ai-rig-radar-2027-pro](https://oraclepantheon.gumroad.com/l/ai-rig-radar-2027-pro?utm_source=github&utm_medium=readme&utm_campaign=lite_to_pro))
- **`$15/mo` Live Oracle Pass:** Weekly refreshed matrices, model/price deltas, and arbitrage briefs

---

Built by **Data Oracle Labs** · MIT Licensed sample data. No benchmark scores are fabricated; `VER`/`EST` labels are preserved in every row.
