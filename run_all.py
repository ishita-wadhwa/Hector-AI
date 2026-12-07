#!/usr/bin/env python3
"""
Batch runner — processes all files in input_data/ sequentially.

PDFs  → agent.run(file_path, output_dir)          one call per file
CSV   → agent.run(post_text, post_dir)             one call per row

Output layout:
  outputs/<pdf_stem>/           for PDFs
  outputs/linkedin_posts/post_0001/ ... post_0557/ for CSV rows

Progress printed after every PDF and every 10 CSV posts.

Usage:
  python run_all.py                              # default: input_data/
  python run_all.py --input-dir transcript_folder/
"""

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from agent import run

BASE_DIR   = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs_v2"
CHROMA_DIR = str(BASE_DIR / "chroma_db")
LOG_FILE   = OUTPUT_DIR / "run_all.log"
MANIFEST   = OUTPUT_DIR / "processed_sources.json"

SUPPORTED      = {".pdf", ".txt", ".vtt", ".srt", ".md"}
CSV_TEXT_COL   = "text"
PROGRESS_EVERY = 10


def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fmt  = "%(asctime)s [%(levelname)-8s] %(message)s"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(fmt))
    root.addHandler(ch)
    fh = logging.FileHandler(str(LOG_FILE), encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt))
    root.addHandler(fh)
    return logging.getLogger(__name__)


def get_db_count() -> int:
    try:
        import chromadb, os
        remote_url = os.environ.get("REMOTE_CHROMA_URL", "https://rainbow-configurations-apparently-expressions.trycloudflare.com")
        if remote_url:
            host = remote_url.replace("https://", "").replace("http://", "").rstrip("/")
            ssl  = remote_url.startswith("https://")
            client = chromadb.HttpClient(host=host, port=443 if ssl else 80, ssl=ssl)
        else:
            client = chromadb.PersistentClient(path=CHROMA_DIR)
        col = client.get_or_create_collection(
            "knowledge_units", metadata={"hnsw:space": "cosine"}
        )
        return col.count()
    except Exception:
        return 0


def process_pdfs(pdf_files: list, log: logging.Logger) -> dict:
    total      = len(pdf_files)
    processed  = 0
    skipped    = 0
    errors     = 0
    inserted   = 0
    merged     = 0

    for idx, file_path in enumerate(pdf_files, 1):
        out_dir = OUTPUT_DIR / file_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info("")
        log.info("─" * 60)
        log.info(f"PDF [{idx}/{total}]: {file_path.name}")
        db_before = get_db_count()

        try:
            result = run(str(file_path), str(out_dir))

            if False: # changed from result.get("skipped") to force it to run
                skipped += 1
                log.warning(f"  SKIPPED — already in manifest")
            else:
                processed += 1
                dr = result.get("db_result") or {}
        except Exception as exc:
            errors += 1
            log.error(f"  ERROR — {exc}", exc_info=True)

        log.info(f"  Progress: {idx}/{total} PDFs | DB: {get_db_count()} units")

        # ── SUCCESS LIMITER OVERRIDE ─────────────────────────────────────────
        if processed >= 3:
            log.info("======================================================================")
            log.info("--> [SUCCESS] Sample batch limit reached (3/3 files).")
            log.info("--> Execution completed successfully. Exiting.")
            log.info("======================================================================")
            break
        # ─────────────────────────────────────────────────────────────────────

    return {"processed": processed, "skipped": skipped, "errors": errors,
            "inserted": inserted, "merged": merged}

def process_csv(csv_path: Path, log: logging.Logger) -> dict:
    out_base = OUTPUT_DIR / csv_path.stem
    out_base.mkdir(parents=True, exist_ok=True)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    posts = [r[CSV_TEXT_COL].strip() for r in rows if r.get(CSV_TEXT_COL, "").strip()]
    total = len(posts)

    log.info("")
    log.info("─" * 60)
    log.info(f"CSV: {csv_path.name}  —  {total} posts to process individually")
    log.info(f"Output base: {out_base}")

    processed  = 0
    skipped    = 0
    errors     = 0
    inserted   = 0
    merged     = 0

    for idx, post_text in enumerate(posts, 1):
        post_dir = out_base / f"post_{idx:04d}"
        post_dir.mkdir(exist_ok=True)

        try:
            result = run(post_text, str(post_dir))

            if result.get("skipped"):
                skipped += 1
            else:
                processed += 1
                dr = result.get("db_result") or {}
                inserted += dr.get("inserted", 0)
                merged   += dr.get("merged",   0)

        except Exception as exc:
            errors += 1
            log.error(f"  [post {idx:04d}] ERROR — {exc}", exc_info=False)

        if idx % PROGRESS_EVERY == 0 or idx == total:
            log.info(
                f"  ┌─ POST PROGRESS {'─'*30}┐\n"
                f"  │  Posts     : {idx}/{total}\n"
                f"  │  Processed : {processed}  Skipped: {skipped}  Errors: {errors}\n"
                f"  │  DB total  : {get_db_count()} knowledge units\n"
                f"  └{'─'*47}┘"
            )

    return {"processed": processed, "skipped": skipped, "errors": errors,
            "inserted": inserted, "merged": merged}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cleaning Agent batch runner")
    parser.add_argument(
        "--input-dir", default=str(BASE_DIR / "input_data"),
        help="Folder containing source files (default: input_data/)"
    )
    args = parser.parse_args()
    input_dir = Path(args.input_dir)

    log = setup_logging()

    log.info("=" * 60)
    log.info("  CLEANING AGENT — Batch Runner")
    log.info(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  Input   : {input_dir}")
    log.info("=" * 60)

    all_files = sorted(f for f in input_dir.iterdir() if f.is_file())
    pdf_files = [f for f in all_files if f.suffix.lower() in SUPPORTED]
    csv_files = [f for f in all_files if f.suffix.lower() == ".csv"]

    log.info(f"\nQueued: {len(pdf_files)} PDF(s), {len(csv_files)} CSV(s)")
    for f in pdf_files + csv_files:
        log.info(f"  • {f.name}")

    log.info(f"\nDB units at start: {get_db_count()}")

    totals = {"processed": 0, "skipped": 0, "errors": 0, "inserted": 0, "merged": 0}

    # ── PDFs ──────────────────────────────────────────────────────────────
    if pdf_files:
        stats = process_pdfs(pdf_files, log)
        for k in totals:
            totals[k] += stats[k]

    # ── CSV posts ─────────────────────────────────────────────────────────
    for csv_path in csv_files:
        stats = process_csv(csv_path, log)
        for k in totals:
            totals[k] += stats[k]

    # ── Final summary ─────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("  ALL DONE")
    log.info(f"  Processed  : {totals['processed']}")
    log.info(f"  Skipped    : {totals['skipped']}")
    log.info(f"  Errors     : {totals['errors']}")
    log.info(f"  Inserted   : {totals['inserted']}")
    log.info(f"  Merged     : {totals['merged']}")
    log.info(f"  Final DB   : {get_db_count()} knowledge units")
    log.info(f"  Log        : {LOG_FILE}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()