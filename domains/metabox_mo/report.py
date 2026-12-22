"""
MetaBox MO Domain - Report Generation
Report generation for multi-objective black-box optimization
"""
import os
import json
import numpy as np
import pandas as pd

PREDICTION_FORMAT = "score|hypervolume|n_solutions"


def _parse_prediction(row):
    """Parse one prediction row into (score, hypervolume, n_solutions)."""
    parts = str(row['prediction']).split('|')
    if len(parts) != 3:
        raise ValueError(
            f"malformed prediction for {row.get('problem_id', 'unknown')}: "
            f"'{row['prediction']}', expected '{PREDICTION_FORMAT}'"
        )
    return float(parts[0]), float(parts[1]), int(float(parts[2]))


def generate_report(output_dir: str, predictions: pd.DataFrame, mode: str = 'train') -> str:
    """
    Generate the multi-objective optimization evaluation report

    Args:
        output_dir: output directory
        predictions: prediction DataFrame
        mode: 'train' or 'test'

    Returns:
        path of the report file
    """
    report_path = os.path.join(output_dir, f'report_{mode}.md')

    print(f"\n{'='*80}")
    print(f"MetaBox MO Optimization Report ({mode.upper()})")
    print(f"{'='*80}\n")

    with open(report_path, 'w') as f:
        f.write(f"# MetaBox MO Optimization Report ({mode.upper()})\n\n")

        f.write("## Overall Statistics\n\n")
        print("## Overall Statistics\n")

        total_problems = len(predictions)
        f.write(f"- **Total Problems**: {total_problems}\n")
        print(f"- Total Problems: {total_problems}")

        scores = []
        hypervolumes = []
        n_solutions_list = []

        for _, row in predictions.iterrows():
            score, hv, n_sol = _parse_prediction(row)
            scores.append(score)
            hypervolumes.append(hv)
            n_solutions_list.append(n_sol)

        if scores:
            avg_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            min_score = float(np.min(scores))
            max_score = float(np.max(scores))
            avg_hv = float(np.mean(hypervolumes))
            avg_n_sol = float(np.mean(n_solutions_list))

            f.write(f"- **Average Score**: {avg_score:.4f} (±{std_score:.4f})\n")
            f.write(f"- **Score Range**: [{min_score:.4f}, {max_score:.4f}]\n")
            f.write(f"- **Average Hypervolume**: {avg_hv:.4f}\n")
            f.write(f"- **Average Pareto Solutions**: {avg_n_sol:.1f}\n\n")

            print(f"- Average Score: {avg_score:.4f} (±{std_score:.4f})")
            print(f"- Score Range: [{min_score:.4f}, {max_score:.4f}]")
            print(f"- Average Hypervolume: {avg_hv:.4f}")
            print(f"- Average Pareto Solutions: {avg_n_sol:.1f}\n")
        else:
            avg_score = std_score = min_score = max_score = 0.0
            avg_hv = avg_n_sol = 0.0
            f.write("- **No valid predictions found**\n\n")
            print("- No valid predictions found!\n")

        # Statistics grouped by suite
        f.write("## Statistics by Suite\n\n")
        print("## Statistics by Suite\n")

        suites = {}
        for _, row in predictions.iterrows():
            suite = row.get('suite', 'unknown')
            score, hv, n_sol = _parse_prediction(row)
            suites.setdefault(suite, {'scores': [], 'hvs': [], 'n_sols': []})
            suites[suite]['scores'].append(score)
            suites[suite]['hvs'].append(hv)
            suites[suite]['n_sols'].append(n_sol)

        for suite, data in suites.items():
            f.write(f"### {suite.upper()}\n")
            f.write(f"- Problems: {len(data['scores'])}\n")
            f.write(f"- Avg Score: {np.mean(data['scores']):.4f} (±{np.std(data['scores']):.4f})\n")
            f.write(f"- Avg Hypervolume: {np.mean(data['hvs']):.4f}\n")
            f.write(f"- Avg Pareto Solutions: {np.mean(data['n_sols']):.1f}\n\n")

            print(f"### {suite.upper()}")
            print(f"  - Problems: {len(data['scores'])}")
            print(f"  - Avg Score: {np.mean(data['scores']):.4f} (±{np.std(data['scores']):.4f})")
            print(f"  - Avg Hypervolume: {np.mean(data['hvs']):.4f}")
            print(f"  - Avg Pareto Solutions: {np.mean(data['n_sols']):.1f}\n")

        # Statistics grouped by dimension
        f.write("## Statistics by Dimension\n\n")
        print("## Statistics by Dimension\n")

        dims = {}
        for _, row in predictions.iterrows():
            dim = row.get('dimension', 'unknown')
            score, hv, _ = _parse_prediction(row)
            dims.setdefault(dim, {'scores': [], 'hvs': []})
            dims[dim]['scores'].append(score)
            dims[dim]['hvs'].append(hv)

        f.write("| Dimension | Problems | Avg Score | Avg HV |\n")
        f.write("|-----------|----------|-----------|--------|\n")
        print("| Dimension | Problems | Avg Score | Avg HV |")
        print("|-----------|----------|-----------|--------|")

        for dim in sorted(dims.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
            data = dims[dim]
            f.write(f"| {dim} | {len(data['scores'])} | {np.mean(data['scores']):.4f} | {np.mean(data['hvs']):.4f} |\n")
            print(f"| {dim} | {len(data['scores'])} | {np.mean(data['scores']):.4f} | {np.mean(data['hvs']):.4f} |")

        f.write("\n")
        print()

        # Detailed results
        f.write("## Detailed Results\n\n")
        f.write("| Problem | Suite | Function | Dimension | Objectives | Score | Hypervolume | N Solutions |\n")
        f.write("|---------|-------|----------|-----------|------------|-------|-------------|-------------|\n")

        print("## Detailed Results\n")
        print("| Problem | Suite | Function | Dimension | Objectives | Score | Hypervolume | N Solutions |")
        print("|---------|-------|----------|-----------|------------|-------|-------------|-------------|")

        for _, row in predictions.iterrows():
            score, hv, n_sol = _parse_prediction(row)
            line = (
                f"| {row.get('problem_id', 'N/A')} | {row.get('suite', 'N/A')} | "
                f"{row.get('function', 'N/A')} | {row.get('dimension', 'N/A')} | "
                f"{row.get('n_objectives', 'N/A')} | {score:.4f} | {hv:.4f} | {n_sol} |"
            )
            f.write(line + "\n")
            print(line)

        f.write("\n")
        print()

        # Conclusions
        f.write("## Conclusions\n\n")
        print("## Conclusions\n")

        if scores:
            if avg_score > 0.8:
                conclusion = "**Excellent performance**: the algorithm achieves strong Pareto front coverage."
            elif avg_score > 0.6:
                conclusion = "**Good performance**: the algorithm performs well but has room for improvement."
            elif avg_score > 0.4:
                conclusion = "**Moderate performance**: the algorithm needs significant improvements."
            else:
                conclusion = "**Poor performance**: the algorithm requires major modifications."

            f.write(conclusion + "\n")
            print(conclusion)
        else:
            f.write("No valid results to analyze.\n")
            print("No valid results to analyze.")

    print(f"\n{'='*80}")
    print(f"Report saved to: {report_path}")
    print(f"{'='*80}\n")

    report_json = {
        'score': avg_score,
        'std_score': std_score,
        'min_score': min_score,
        'max_score': max_score,
        'mean_hypervolume': avg_hv,
        'mean_n_solutions': avg_n_sol,
        'total_problems': total_problems,
        'valid_predictions': len(scores),
    }

    json_path = os.path.join(output_dir, 'report.json')
    with open(json_path, 'w') as f:
        json.dump(report_json, f, indent=2)
    print(f"JSON report saved to: {json_path}")

    return report_path