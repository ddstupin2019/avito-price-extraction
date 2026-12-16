"""Train the V6 Hybrid recipe and write a verified answer CSV."""

import argparse
import contextlib
import csv
import os
import sys
import tempfile
from pathlib import Path

from approaches.common import solution


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "error: invalid command arguments; use --help for usage\n")


def main(argv=None):
    parser = _ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train", type=Path, default=Path("train.csv"), help="labeled training CSV")
    parser.add_argument("--test", type=Path, default=Path("test.csv"), help="inference CSV")
    parser.add_argument("--output", type=Path, default=Path("generated/v6/answer.csv"),
                        help="new answer CSV; existing files are not overwritten")
    args = parser.parse_args(argv)

    try:
        if any(args.output.resolve() == source.resolve() for source in (args.train, args.test)):
            raise ValueError("output must differ from the input files")
        if os.path.lexists(args.output):
            raise ValueError("output already exists; choose a new --output")
    except ValueError as exc:
        # Only the two controlled collision messages are safe to display.
        message = str(exc)
        if message not in ("output must differ from the input files",
                           "output already exists; choose a new --output"):
            message = "unable to validate input and output paths"
        print(f"error: {message}", file=sys.stderr)
        return 2
    except OSError:
        print("error: unable to validate input and output paths", file=sys.stderr)
        return 2

    try:
        training = solution.read_rows(args.train)
        inference = solution.read_rows(args.test)
    except (csv.Error, UnicodeError, ValueError, OSError):
        print("error: unable to read or validate the input CSV files", file=sys.stderr)
        return 2

    try:
        if not training or not inference:
            raise ValueError("training and test CSVs must both contain rows")
        if any(not row.get("target", "").strip() for row in training):
            raise ValueError("every training row must have a nonblank target")
        ids = [row["chat_id"] for row in inference]
        if len(set(ids)) != len(ids):
            raise ValueError("test chat_id values must be unique")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".run_v6-") as temp_dir:
            from approaches.v6 import v6

            features = [{"payload": row["payload"], "vertical": row["vertical"]}
                        for row in inference]
            print("Starting V6 Hybrid fitting and prediction; this may take a while.",
                  file=sys.stderr, flush=True)
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                predictions = v6.predict(training, features, method="hybrid")
            temporary = Path(temp_dir) / "answer.csv"
            solution.write_answer(temporary, inference, predictions)
            os.link(temporary, args.output)
    except FileExistsError:
        print("error: output already exists; choose a new --output", file=sys.stderr)
        return 2
    except Exception:
        print("error: prediction or output failed; check inputs and output permissions. "
              "For model assets and CUDA setup, see README.md.", file=sys.stderr)
        return 2
    print("Prediction file published successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
