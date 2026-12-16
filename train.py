"""Train a new, locally trusted V6 Hybrid bundle from a labeled CSV."""

import os
import sys
from pathlib import Path

from approaches.common import solution
from approaches.v6 import saved
from run_v6 import _ArgumentParser


def main(argv=None):
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--model", type=Path, default=Path("generated/v6/model"))
    args = parser.parse_args(argv)
    try:
        if os.path.lexists(args.model):
            print("error: model destination already exists; choose a new --model path", file=sys.stderr)
            return 2
        rows = solution.read_rows(args.train)
        if not rows or any(not row.get("target", "").strip() for row in rows):
            print("error: training CSV must contain rows with nonblank targets", file=sys.stderr)
            return 2
    except Exception:
        print("error: unable to read or validate the training CSV; check --train", file=sys.stderr)
        return 2
    try:
        print("Training V6 Hybrid; this may take a while.", file=sys.stderr, flush=True)
        saved.train(rows, args.model)
        print("Model bundle published successfully.")
        return 0
    except FileExistsError:
        print("error: model destination already exists; choose a new --model path", file=sys.stderr)
        return 2
    except Exception:
        print("error: training failed; check the input CSV, model dependencies and destination permissions", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
