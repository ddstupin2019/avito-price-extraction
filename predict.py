"""Predict with a trusted, locally created V6 Hybrid bundle."""

import os
import sys
import tempfile
from pathlib import Path

from approaches.common import solution
from approaches.v6 import saved
from run_v6 import _ArgumentParser


def main(argv=None):
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument("--model", type=Path, default=Path("generated/v6/model"))
    parser.add_argument("--output", type=Path, default=Path("generated/v6/answer.csv"))
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        model = args.model.resolve()
        if output == model or model in output.parents:
            print("error: --output must be outside the model directory; choose a new --output", file=sys.stderr)
            return 2
        if os.path.lexists(args.output):
            print("error: output already exists; choose a new --output", file=sys.stderr)
            return 2
        if output == args.test.resolve():
            print("error: --output must differ from the input CSV", file=sys.stderr)
            return 2
        rows = solution.read_rows(args.test)
        if not rows:
            print("error: test CSV must contain at least one row", file=sys.stderr)
            return 2
        if len({row["chat_id"] for row in rows}) != len(rows):
            print("error: test CSV must have unique chat_id values", file=sys.stderr)
            return 2
        features = [{key: row[key] for key in ("payload", "vertical")} for row in rows]
    except Exception:
        print("error: unable to read or validate the test CSV or paths; check --test and --output", file=sys.stderr)
        return 2
    try:
        print("Loading trusted V6 bundle and predicting.", file=sys.stderr, flush=True)
        predictions = saved.predict(features, args.model)
    except Exception:
        if not os.path.lexists(args.model):
            print("error: model directory is missing; train a model or select an existing --model", file=sys.stderr)
        else:
            print("error: prediction failed; check the trusted model bundle, dependencies and test CSV", file=sys.stderr)
        return 2
    try:
        output = args.output.resolve()
        model = args.model.resolve()
        if output == model or model in output.parents:
            print("error: --output must be outside the model directory; choose a new --output", file=sys.stderr)
            return 2
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".predict-v6-") as temp:
            temporary = Path(temp) / "answer.csv"
            solution.write_answer(temporary, rows, predictions)
            os.link(temporary, args.output)
        print("Prediction file published successfully.")
        return 0
    except FileExistsError:
        print("error: output already exists; choose a new --output", file=sys.stderr)
        return 2
    except Exception:
        print("error: unable to publish predictions; check output permissions and prediction results", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
