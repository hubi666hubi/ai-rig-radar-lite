#!/usr/bin/env python3
"""
Pure-stdlib OpenRouter Sentinel Runner (v5.1) for GitHub Actions / local cron.
Zero external dependencies.

Outputs inside --out-dir (default: current directory):
  - openrouter_free_latest.csv
  - sentinel_state.json
  - alert_issue_body.md (only when actionable events occur)
Also writes GitHub Actions outputs when GITHUB_OUTPUT env var is set:
  changed=true|false
  actionable=true|false
  summary=<one-line summary>
Optional webhooks via env vars:
  DISCORD_WEBHOOK_URL, SLACK_WEBHOOK_URL
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
PRICE_DROP_THRESHOLD_PCT = 10.0
PRICE_HIKE_THRESHOLD_PCT = 25.0

OPEN_WEIGHT_PREFIXES = (
    "meta-llama/", "meta/", "qwen/", "deepseek/", "mistralai/", "google/gemma",
    "microsoft/phi", "nvidia/nemotron", "nvidia/llama", "tencent/hy", "z-ai/glm",
    "openai/gpt-oss", "allenai/", "cohere/", "nousresearch/", "moonshotai/kimi",
    "minimax/", "prime-intellect/intellect", "ibm-granite/", "baidu/ernie",
)


def parse_per_m(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return round(val * 1_000_000.0, 4)


def is_open_weight(model: dict[str, Any]) -> bool:
    mid = str(model.get("id") or "").lower()
    if model.get("hugging_face_id"):
        return True
    base = mid.split(":", 1)[0]
    return any(base.startswith(p) for p in OPEN_WEIGHT_PREFIXES)


def pct_change(prev: float | None, curr: float | None) -> float | None:
    if prev is None or curr is None or prev <= 0:
        return None
    return round(((curr - prev) / prev) * 100.0, 2)


def fetch_openrouter(timeout: int = 25) -> tuple[bytes, list[dict[str, Any]]]:
    req = urllib.request.Request(
        OPENROUTER_URL,
        headers={"Accept": "application/json", "User-Agent": "DataOracleSentinelRunner/5.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    payload = json.loads(raw.decode("utf-8"))
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("OpenRouter API returned empty data array")
    return raw, data


def post_json_webhook(url: str, body: dict[str, Any], timeout: int = 12) -> bool:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "DataOracleSentinelRunner/5.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except urllib.error.URLError:
        return False


def write_github_output(outputs: dict[str, str]) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with Path(gh_out).open("a", encoding="utf-8") as f:
        for k, v in outputs.items():
            clean = str(v).replace("\n", " ").strip()
            f.write(f"{k}={clean}\n")


def run(out_dir: Path, raw_file: Path | None = None, dry_run: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "openrouter_free_latest.csv"
    state_path = out_dir / "sentinel_state.json"
    issue_path = out_dir / "alert_issue_body.md"

    if raw_file is not None:
        raw = raw_file.read_bytes()
        models = json.loads(raw.decode("utf-8")).get("data", [])
    else:
        raw, models = fetch_openrouter()

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha_prefix = hashlib.sha256(raw).hexdigest()[:16]

    prev_state: dict[str, Any] = {}
    if state_path.is_file():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
    prev_prices: dict[str, Any] = prev_state.get("prices", {})
    has_baseline = bool(prev_prices)

    curr_prices: dict[str, Any] = {}
    free_rows: list[dict[str, Any]] = []
    providers: set[str] = set()
    open_count = 0
    ctx_1m_count = 0

    for m in models:
        mid = str(m.get("id") or "")
        if not mid:
            continue
        providers.add(mid.split("/", 1)[0])
        pricing = m.get("pricing") or {}
        prompt_m = parse_per_m(pricing.get("prompt"))
        comp_m = parse_per_m(pricing.get("completion"))
        is_free = prompt_m == 0.0 and comp_m == 0.0
        open_w = is_open_weight(m)
        ctx = int(m.get("context_length") or 0)
        modality = str((m.get("architecture") or {}).get("modality") or "text->text")

        if open_w:
            open_count += 1
        if ctx >= 1_000_000:
            ctx_1m_count += 1

        curr_prices[mid] = {
            "name": str(m.get("name") or mid),
            "prompt": prompt_m,
            "completion": comp_m,
            "context_length": ctx,
            "is_free": is_free,
            "is_open_weight": open_w,
        }
        if is_free:
            free_rows.append({
                "id": mid,
                "name": str(m.get("name") or mid),
                "context_length": ctx,
                "modality": modality,
                "is_open_weight": "true" if open_w else "false",
            })

    free_rows.sort(key=lambda r: (-int(r["context_length"]), r["id"]))

    new_free: list[dict[str, Any]] = []
    price_drops: list[dict[str, Any]] = []
    price_hikes: list[dict[str, Any]] = []
    removed: list[str] = []

    if has_baseline:
        for mid, curr in curr_prices.items():
            prev = prev_prices.get(mid)
            if prev is None:
                if curr["is_free"]:
                    new_free.append({"id": mid, **curr})
                continue
            p_pct = pct_change(prev.get("prompt"), curr.get("prompt"))
            c_pct = pct_change(prev.get("completion"), curr.get("completion"))
            min_pct = min(p_pct if p_pct is not None else 0.0, c_pct if c_pct is not None else 0.0)
            max_pct = max(p_pct if p_pct is not None else 0.0, c_pct if c_pct is not None else 0.0)
            if min_pct <= -PRICE_DROP_THRESHOLD_PCT:
                price_drops.append({
                    "id": mid,
                    "prev_in": prev.get("prompt"),
                    "curr_in": curr.get("prompt"),
                    "in_pct": p_pct,
                    "prev_out": prev.get("completion"),
                    "curr_out": curr.get("completion"),
                    "out_pct": c_pct,
                })
            elif max_pct >= PRICE_HIKE_THRESHOLD_PCT:
                price_hikes.append({
                    "id": mid,
                    "prev_in": prev.get("prompt"),
                    "curr_in": curr.get("prompt"),
                    "in_pct": p_pct,
                    "prev_out": prev.get("completion"),
                    "curr_out": curr.get("completion"),
                    "out_pct": c_pct,
                })
        removed = sorted(mid for mid in prev_prices if mid not in curr_prices)

    changed = (not prev_state) or (curr_prices != prev_prices)
    actionable = has_baseline and bool(new_free or price_drops or price_hikes)

    if not dry_run:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "name", "context_length", "modality", "is_open_weight"])
            writer.writeheader()
            writer.writerows(free_rows)

        new_state = {
            "schema_version": "5.1",
            "generated_at_utc": now_iso,
            "raw_sha256_prefix": sha_prefix,
            "headline_stats": {
                "total_endpoints": len(curr_prices),
                "free_endpoints": len(free_rows),
                "open_weight_endpoints": open_count,
                "context_1m_plus_endpoints": ctx_1m_count,
                "unique_providers": len(providers),
            },
            "diff_counts": {
                "new_free_models": len(new_free),
                "price_drops_10pct_plus": len(price_drops),
                "price_hikes_25pct_plus": len(price_hikes),
                "removed_endpoints": len(removed),
            },
            "prices": curr_prices,
        }
        state_path.write_text(json.dumps(new_state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if actionable:
            lines = [
                f"## OpenRouter Sentinel Alert ({now_iso})",
                "",
                f"- Endpoints: **{len(curr_prices)}** | Free: **{len(free_rows)}** | Open-weight: **{open_count}** | SHA `{sha_prefix}`",
                "",
            ]
            if new_free:
                lines.append("### New Free ($0) Models")
                for item in new_free[:15]:
                    lines.append(f"- `{item['id']}` ({item['context_length']} ctx, open={item['is_open_weight']})")
                lines.append("")
            if price_drops:
                lines.append("### Price Drops (≥10%)")
                for item in price_drops[:20]:
                    lines.append(f"- `{item['id']}`: in `${item['prev_in']} → ${item['curr_in']}` ({item['in_pct']}%), out `${item['prev_out']} → ${item['curr_out']}` ({item['out_pct']}%)")
                lines.append("")
            if price_hikes:
                lines.append("### Price Hikes (≥25%)")
                for item in price_hikes[:20]:
                    lines.append(f"- `{item['id']}`: in `${item['prev_in']} → ${item['curr_in']}` ({item['in_pct']}%), out `${item['prev_out']} → ${item['curr_out']}` ({item['out_pct']}%)")
                lines.append("")
            lines.append("Live HUD: https://data-oracle-labs-radar.hubi666hubi.workers.dev/#pricediff")
            issue_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = (
        f"endpoints={len(curr_prices)} free={len(free_rows)} open={open_count} "
        f"new_free={len(new_free)} drops={len(price_drops)} hikes={len(price_hikes)} sha={sha_prefix}"
    )

    webhooks_sent = {"discord": False, "slack": False}
    if actionable and not dry_run:
        discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
        slack_url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
        msg = f"[Data Oracle Sentinel] {summary}\nhttps://data-oracle-labs-radar.hubi666hubi.workers.dev/#pricediff"
        if discord_url:
            webhooks_sent["discord"] = post_json_webhook(discord_url, {"content": msg})
        if slack_url:
            webhooks_sent["slack"] = post_json_webhook(slack_url, {"text": msg})

    write_github_output({
        "changed": "true" if changed else "false",
        "actionable": "true" if actionable else "false",
        "summary": summary,
    })

    result = {
        "ok": True,
        "generated_at_utc": now_iso,
        "raw_sha256_prefix": sha_prefix,
        "changed": changed,
        "actionable": actionable,
        "summary": summary,
        "headline_stats": {
            "total_endpoints": len(curr_prices),
            "free_endpoints": len(free_rows),
            "open_weight_endpoints": open_count,
            "context_1m_plus_endpoints": ctx_1m_count,
            "unique_providers": len(providers),
        },
        "diff_counts": {
            "new_free_models": len(new_free),
            "price_drops_10pct_plus": len(price_drops),
            "price_hikes_25pct_plus": len(price_hikes),
            "removed_endpoints": len(removed),
        },
        "webhooks_sent": webhooks_sent,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenRouter Sentinel Runner (pure stdlib)")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory for CSV & state JSON")
    parser.add_argument("--raw-file", type=Path, default=None, help="Optional local OpenRouter JSON snapshot (for tests)")
    parser.add_argument("--dry-run", action="store_true", help="Compute diff without writing files or webhooks")
    args = parser.parse_args()
    try:
        run(args.out_dir, raw_file=args.raw_file, dry_run=args.dry_run)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
