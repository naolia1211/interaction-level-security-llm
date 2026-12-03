"""Validate a dataset JSONL file against the sample schema.

    python -m thesis_sec.data.schema.validate FILE [FILE ...]

Exit code 0 if no errors (warnings are printed), 1 otherwise.
"""
import argparse
import sys

from thesis_sec.data.schema.sample import has_errors, read_jsonl, validate_dataset


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    failed = False
    for path in args.files:
        try:
            records, lines = read_jsonl(path)
        except (OSError, ValueError) as e:
            print(f"ERROR {e}")
            failed = True
            continue
        issues = validate_dataset(records, lines)
        for i in issues:
            print(f"{path}: {i}")
        n_err = sum(i.level == "error" for i in issues)
        print(f"{path}: {len(records)} samples, {n_err} error(s), {len(issues) - n_err} warning(s)")
        failed |= has_errors(issues)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
