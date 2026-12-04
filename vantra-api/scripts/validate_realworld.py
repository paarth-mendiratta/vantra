"""Validate the local PARSeq OCR pipeline against supplied real-world plate labels.

Uses the existing sonnetechnology/license-plate-text-recognition-full test parquet
and its annotated first plate crop per row. The supplied text includes TrOCR
pseudo-labels, so scores measure annotation agreement, not independently verified
recognition accuracy. This historically reused split is not a fresh test and a
single recognizer run cannot establish a globally best OCR model.

Run: python scripts/validate_realworld.py [--output results/report.json]
Writes machine-readable results under results/ by default; historical
docs/REALWORLD_OCR.md and benchmark artifacts are never rewritten.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
from PIL import Image

from app.config import REPO_ROOT
from app.ml import ocr, parseq

PARQUET = REPO_ROOT / "data" / "realworld" / "test.parquet"
CONFIDENCE_THRESHOLD = 0.30


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON output path (default: a timestamped file under results/)")
    args = parser.parse_args()
    generated_at = datetime.now(timezone.utc)

    # Measure the local recognizer even if the deployment opted into a remote VLM.
    os.environ["VANTRA_VLM_FALLBACK"] = "0"
    # A missing/corrupt checkpoint must abort visibly, not yield fallback scores.
    checkpoint = parseq.checkpoint_path()
    model = {**parseq.model_info(), "checkpoint_name": checkpoint.name,
             "checkpoint_path": str(checkpoint)}
    output = args.output or (REPO_ROOT / "results" /
                             f"realworld_{parseq.MODEL_NAME}_{model['checkpoint_sha256'][:8]}_{generated_at.strftime('%Y%m%dT%H%M%S%fZ')}.json")
    rows = pq.read_table(str(PARQUET)).to_pylist()
    records = []
    exact = readable = edits = reference_chars = empty = 0
    for row_index, row in enumerate(rows):
        supplied_label = row["target"][0]
        target = re.sub(r"[^A-Z0-9]", "", supplied_label.upper())
        if len(target) < 3:
            continue
        bbox = [int(v) for v in row["bbox"][0]]
        with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
            crop = image.convert("RGB").crop(tuple(bbox))
        text, confidence = ocr.read_plate(crop)
        distance = lev(text, target)
        exact += distance == 0
        readable += bool(text and confidence > CONFIDENCE_THRESHOLD)
        empty += not text
        edits += distance
        reference_chars += len(target)
        records.append({"row_index": row_index, "supplied_label": supplied_label,
                        "target": target, "bbox": bbox, "prediction": text,
                        "confidence": confidence, "edit_distance": distance})

    count = len(records)
    result = {
        "schema_version": 1,
        "generated_at_utc": generated_at.isoformat(),
        "engine": "PARSeq",
        "model": model,
        "dataset": {
            "path": str(PARQUET),
            "source_url": "https://huggingface.co/datasets/sonnetechnology/license-plate-text-recognition-full",
            "license": "CC BY 4.0",
            "split": "historically reused test",
            "total_rows": len(rows),
            "skipped_short_labels": len(rows) - count,
            "label_provenance": "Dataset-supplied text includes TrOCR-generated pseudo-labels; no independent human transcription audit is performed here. Scores measure agreement with supplied annotations.",
        },
        "protocol": {
            "crop": "first annotated plate bounding box per row",
            "eligible_labels": "at least three characters after uppercase ASCII-alphanumeric normalization",
            "recognition": "production read_plate using the configured PARSeq checkpoint, with remote VLM fallback disabled",
            "preprocessing": "native PARSeq RGB 32x128 bicubic preprocessing; no external upscaling or positional remap",
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "metric_denominators": "Exact agreement uses every eligible image; CER divides the sum of Levenshtein edits by the sum of supplied-label characters over every eligible image, including low-confidence and empty predictions. CER is not clipped at 100%.",
        },
        "metrics": {
            "evaluated_images": count,
            "exact_matches": exact,
            "exact_agreement_pct": 100 * exact / count if count else None,
            "edit_distance_sum": edits,
            "reference_characters": reference_chars,
            "character_error_rate_pct": 100 * edits / reference_chars if reference_chars else None,
            "empty_predictions": empty,
            "reads_above_confidence_threshold": readable,
            "reads_above_confidence_threshold_pct": 100 * readable / count if count else None,
        },
        "limitations": [
            "Retrospective validation on a locally reused split, not a fresh prospective test.",
            "Agreement with supplied pseudo-labels is not human-verified recognition accuracy.",
            "Upstream pretraining overlap with evaluation images is unverified.",
            "Annotated-crop recognition does not measure full-scene plate localization or end-to-end ANPR.",
            "One PARSeq run is not a model comparison or proof of a globally best recognizer.",
        ],
        "predictions": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"engine": result["engine"], "model": model,
                      "metrics": result["metrics"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
