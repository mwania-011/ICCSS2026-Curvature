import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_csv", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    rows = []
    for path in root.rglob("metrics.json"):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        row = {"path": str(path)}
        row.update(payload.get("config", {}))
        row.update(payload.get("metrics", {}))
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {root}")

    df = pd.DataFrame(rows)
    outpath = Path(args.output_csv)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)
    print(df)
    print(f"Saved summary to {outpath}")


if __name__ == "__main__":
    main()
