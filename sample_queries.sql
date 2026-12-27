-- AI Rig Radar 2027 (LITE Sample) — DuckDB Starter Queries
-- Usage: duckdb -c ".read sample_queries.sql"
-- Baseline CSV (v4.0): 14 verified flagship models x 6 quantizations = 84 rows (incl. tencent/hy4.1-flash)
-- Reference hardware snapshot: 32 GB VRAM simulated baseline (RTX 5090-class, ~1,290 GB/s effective), 8,192-token FP16 KV cache.
-- Note: est_tok_per_sec values are analytical bandwidth/active-weight estimates (not wall-clock benchmarks).

-- Query 1: Best models that fit 100% inside 32 GB VRAM without CPU offload (sorted by est_tok_per_sec)
SELECT
    model_id,
    category,
    CASE WHEN is_moe THEN 'MoE' ELSE 'Dense' END AS arch,
    total_params_b,
    active_params_b,
    quant,
    quality_score,
    ROUND(weights_gb, 2) AS weights_gb,
    ROUND(kv_cache_gb, 2) AS kv_cache_gb,
    ROUND(total_vram_gb, 2) AS total_vram_gb,
    verdict,
    ROUND(est_tok_per_sec, 1) AS est_tok_per_sec,
    spec_source,
    ollama_cmd
FROM read_csv_auto('ai_rig_radar_sample.csv')
WHERE gpu_offload_pct = 100
  AND verdict IN ('FULL_GPU_FAST', 'TIGHT_GPU')
ORDER BY est_tok_per_sec DESC, quality_score DESC
LIMIT 15;

-- Query 2: MoE vs Dense memory-efficiency showdown at Q4_K_M (active vs total parameter ratio)
SELECT
    model_id,
    family,
    CASE WHEN is_moe THEN 'MoE' ELSE 'Dense' END AS arch,
    total_params_b,
    active_params_b,
    ROUND(active_params_b * 100.0 / total_params_b, 1) AS active_param_pct,
    max_ctx,
    ROUND(total_vram_gb, 2) AS q4_total_vram_gb,
    ROUND(decode_read_gb, 2) AS q4_decode_read_gb,
    verdict,
    ROUND(est_tok_per_sec, 1) AS est_tok_per_sec,
    license,
    spec_source
FROM read_csv_auto('ai_rig_radar_sample.csv')
WHERE quant = 'Q4_K_M'
ORDER BY active_param_pct ASC, total_params_b ASC;

-- Query 3: Quantization footprint ladder (best quality quant per model that still fits <= 16 GB, <= 32 GB, or <= 128 GB)
SELECT
    model_id,
    quant,
    quality_score,
    ROUND(total_vram_gb, 2) AS total_vram_gb,
    CASE
        WHEN total_vram_gb <= 16.0 THEN 'Fits 16 GB'
        WHEN total_vram_gb <= 32.0 THEN 'Fits 32 GB (e.g., RTX 5090)'
        WHEN total_vram_gb <= 96.0 THEN 'Fits 96 GB (e.g., M5 Ultra 96 GB)'
        WHEN total_vram_gb <= 128.0 THEN 'Fits 128 GB (e.g., Strix Halo 128 GB)'
        WHEN total_vram_gb <= 256.0 THEN 'Fits 256 GB (e.g., M5 Ultra 256 GB)'
        ELSE 'Needs >256 GB'
    END AS min_memory_tier,
    license,
    spec_source
FROM read_csv_auto('ai_rig_radar_sample.csv')
WHERE quant IN ('IQ2_XXS', 'Q3_K_M', 'Q4_K_M', 'Q8_0')
ORDER BY total_params_b ASC, model_id ASC, quality_score DESC;
