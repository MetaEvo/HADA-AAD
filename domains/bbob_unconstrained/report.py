import os
import json
import math


def report_bbob_unconstrained(dname):
    """Read `predictions.csv` created by the harness and produce a report.json.

    The predictions file is expected at `os.path.join(dname, 'predictions.csv')`
    with a column `prediction` holding the string
    "score|gbest_f|initial_gbest_f|opt_val" produced by dqn_de_util.

    The per-problem score is the relative-improvement index
    RI = (f(x0) - f(xbest)) / (f(x0) - f(x*)), clipped to [0, 1], and the
    report averages it over the evaluated problems.
    """
    import pandas as pd

    path = os.path.join(dname, "predictions.csv")
    df = pd.read_csv(path, dtype=str)
    if df.empty:
        report = {"score": 0.0, "mean_gbest_f": None, "total": 0}
        print(json.dumps(report, indent=2))
        with open(os.path.join(dname, "report.json"), "w") as f:
            json.dump(report, f, indent=2)
        return report, os.path.join(dname, "report.json")

    # parse prediction values (predictions.csv only contains the evaluated split)
    scores = []
    gbest_f_vals = []
    
    for _, row in df.iterrows():
        pred = row['prediction']
        # Parse the new format "score|gbest_f|initial_gbest_f|opt_val"
        parts = str(pred).split('|')
        if len(parts) != 4:
            raise ValueError(
                f"malformed prediction for {row.get('problem_id', 'unknown')}: {pred}"
            )
        scores.append(float(parts[0]))
        if parts[1]:  # No objective was observed if all seeds failed on this problem.
            gbest_f_vals.append(float(parts[1]))

    total = len(df)
    if len(scores) == 0:
        report = {"score": 0.0, "mean_gbest_f": None, "total": total}
    else:
        mean_score = float(sum(scores) / len(scores))
        mean_gbest = float(sum(gbest_f_vals) / len(gbest_f_vals)) if gbest_f_vals else None
        report = {"score": float(mean_score), "mean_gbest_f": float(mean_gbest) if mean_gbest is not None else None, "total": total, "mean_score": float(mean_score)}

    report_path = os.path.join(dname, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return report, report_path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', required=True)
    args = parser.parse_args()
    report_bbob_unconstrained(args.dname)