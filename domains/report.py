"""Report entry point: score a generation's predictions on its domain."""

import argparse

SUPPORTED_DOMAINS = ["bbob_unconstrained", "bbob_constrained", "metabox_mo"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dname", required=True, help="Generation folder with predictions.csv")
    parser.add_argument(
        "--split",
        type=str,
        default="validate",
        choices=["train", "validate", "test"],
        help="Split that was evaluated by the harness",
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=SUPPORTED_DOMAINS,
        required=True,
        help="Domain to evaluate",
    )
    args = parser.parse_args()

    if args.domain == "bbob_unconstrained":
        from domains.bbob_unconstrained.report import report_bbob_unconstrained
        report_bbob_unconstrained(args.dname)
    elif args.domain == "bbob_constrained":
        from domains.bbob_constrained.report import report_bbob_constrained
        report_bbob_constrained(args.dname)
    else:
        import os
        import pandas as pd
        from domains.metabox_mo.report import generate_report
        predictions = pd.read_csv(os.path.join(args.dname, "predictions.csv"))
        generate_report(args.dname, predictions, mode=args.split)


if __name__ == "__main__":
    main()
