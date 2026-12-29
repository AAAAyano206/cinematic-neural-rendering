"""Export measured fold summaries and per-view errors without dataset or render records."""
import argparse
import json
from pathlib import Path


def export(source):
    folds = []
    for fold in source["folds"]:
        training = {key: value for key, value in fold["training"].items()
                    if key not in {"input_sha256", "prediction_sha256"}}
        views = [{key: value for key, value in view.items() if key != "render_sha256"}
                 for view in fold["views"]]
        folds.append({**fold, "training": training, "views": views})
    return {**source, "folds": folds}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    source = json.loads(args.source.read_text())
    args.destination.write_text(json.dumps(export(source), indent=2, allow_nan=False) + "\n")
