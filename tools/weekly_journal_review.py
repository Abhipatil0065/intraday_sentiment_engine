"""Read-only weekly trading journal & bias-balance review script.

Usage:
    python tools/weekly_journal_review.py
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict


def main() -> None:
    src = os.path.join("data", "intraday_sentiment.db")
    if not os.path.exists(src):
        print(f"Database not found: {src}")
        return
    tmp = os.path.join(tempfile.gettempdir(), "weekly_journal_review.db")
    shutil.copy2(src, tmp)

    con = sqlite3.connect(tmp)
    cur = con.cursor()
    cur.execute("""
        SELECT ai.asset,
               COALESCE(na.analysis_mode, CASE WHEN na.llm_used=1 THEN 'llm' ELSE 'heuristic' END) AS mode,
               ai.direction,
               COUNT(*)
        FROM asset_impact ai
        JOIN news_article na ON na.id = ai.article_id
        WHERE ai.created_at >= datetime('now', '-7 days')
        GROUP BY ai.asset, mode, ai.direction
        ORDER BY ai.asset, mode, ai.direction
    """)
    by_am: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for asset, mode, direction, cnt in cur.fetchall():
        by_am[(asset, mode)][direction] += cnt

    print("=== WEEKLY NEWS SENTIMENT BALANCE (last 7 days) ===")
    for (asset, mode) in sorted(by_am):
        c = by_am[(asset, mode)]
        tot = sum(c.values())
        print(
            f"  {asset:6s} {mode:10s} | "
            f"BULL={c['BULLISH']:4d} ({c['BULLISH']*100/max(tot,1):4.1f}%) "
            f"BEAR={c['BEARISH']:4d} ({c['BEARISH']*100/max(tot,1):4.1f}%) "
            f"NEUT={c['NEUTRAL']:4d} MIX={c['MIXED']:4d} tot={tot}"
        )

    cur.execute("""
        SELECT COUNT(*),
               SUM(CASE WHEN llm_used=1 THEN 1 ELSE 0 END)
        FROM news_article
        WHERE created_at >= datetime('now', '-7 days')
    """)
    total_art, llm_art = cur.fetchone()
    llm_art = llm_art or 0
    fb_pct = 100.0 * (total_art - llm_art) / max(total_art, 1)
    print(f"\nLLM coverage: {llm_art}/{total_art} articles ({100-fb_pct:.1f}% LLM, {fb_pct:.1f}% fallback)")
    con.close()


if __name__ == "__main__":
    main()
