#!/usr/bin/env python3
"""Replace the plate strings in results/*.json with descriptors.

Run it after any evaluation, before committing the results:

    python3 scripts/redact_results.py

Each failure record keeps its plate id, gains ``gt_shape`` / ``pred_shape``
(4d+3l for four digits and three letters) and, where both sides are present, an
``edits`` count. The metrics themselves are not touched.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.redact import redact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    changed = 0
    for path in sorted(glob.glob(os.path.join(args.results, "*.json"))):
        doc = json.load(open(path, encoding="utf-8"))
        before = json.dumps(doc, ensure_ascii=False, sort_keys=True)
        doc = redact(doc)
        after = json.dumps(doc, ensure_ascii=False, sort_keys=True)
        if after != before:
            json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            changed += 1
            print(f"redacted {path}")
    print(f"{changed} file(s) changed")


if __name__ == "__main__":
    main()
