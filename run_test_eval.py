#!/usr/bin/env python3
"""Unified entry point for evaluating one HADA generation on the held-out test set.

Given a HADA experiment folder and a generation id, this script:

1. Locates `gen_<genid>` inside the experiment folder.
2. Collects the patch sequence of that generation (it and all of its ancestors)
   via `utils.gl_utils.get_patch_files`, exactly like the evolution loop does.
3. Builds a Docker container from the experiment's `gen_initial/hada` snapshot,
   applies the patches with `utils.gl_utils.apply_diffs_container`, and runs
   `domains.harness` + `domains.report` with `--split test`.

This is the only supported way to evaluate on the test split. The HADA
evolution loop (generate_loop.py / setup_initial.sh) never passes
`--split test` and therefore never reads `test_dataset.csv`.

Usage:
    python run_test_eval.py --exp_dir outputs/generate_20260901_221708_346043 --gen 12
    python run_test_eval.py --exp_dir outputs/generate_20260901_221708_346043 --gen initial
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.constants import REPO_NAME
from utils.domain_utils import get_domain_test_subset
from utils.gl_utils import get_patch_files

SUPPORTED_DOMAINS = ["bbob_unconstrained", "bbob_constrained", "metabox_mo"]


def resolve_gen_dir(exp_dir, genid):
    gen_dir = os.path.join(exp_dir, f"gen_{genid}")
    if not os.path.isdir(gen_dir):
        raise FileNotFoundError(
            f"generation folder not found: {gen_dir}"
        )
    return gen_dir


def detect_domain(gen_dir):
    """Detect the evaluated domain from the `<domain>_eval*` folders of a generation."""
    candidates = []
    for name in os.listdir(gen_dir):
        if not name.endswith("_eval") and "_eval_" not in name:
            continue
        folder = os.path.join(gen_dir, name)
        if not os.path.isdir(folder):
            continue
        domain = name.split("_eval")[0]
        if domain in SUPPORTED_DOMAINS and domain not in candidates:
            candidates.append(domain)
    if not candidates:
        raise ValueError(
            f"could not detect a supported domain in {gen_dir}; "
            f"pass --domain explicitly (supported: {SUPPORTED_DOMAINS})"
        )
    if len(candidates) > 1:
        raise ValueError(
            f"multiple domains detected in {gen_dir}: {candidates}; pass --domain explicitly"
        )
    return candidates[0]


def collect_patch_files(exp_dir, genid):
    """Patches of this generation plus all of its ancestors, oldest first."""
    patches = get_patch_files(exp_dir, genid)
    for patch in patches:
        if not os.path.exists(patch):
            raise FileNotFoundError(f"recorded patch file is missing: {patch}")
    return patches


def read_score(output_dir):
    report_path = os.path.join(output_dir, "report.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"report.json was not produced: {report_path}")
    with open(report_path) as f:
        return json.load(f).get("score")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one HADA generation on the test split."
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        required=True,
        help="HADA experiment folder (contains gen_initial/ and gen_<n>/ folders)",
    )
    parser.add_argument(
        "--gen",
        type=str,
        required=True,
        help="Generation id to evaluate, e.g. 12 or 'initial'",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        choices=SUPPORTED_DOMAINS,
        help="Domain to evaluate; auto-detected from the generation folder when omitted",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Output run id (default: test_gen_<gen>)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of test problems to evaluate, -1 for all",
    )
    parser.add_argument(
        "--num_workers", type=int, default=5, help="Number of parallel workers"
    )
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    exp_dir = os.path.abspath(args.exp_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"experiment folder not found: {exp_dir}")

    genid = args.gen
    gen_dir = resolve_gen_dir(exp_dir, genid)

    domain = args.domain if args.domain is not None else detect_domain(gen_dir)

    root_dir = os.path.join(exp_dir, f"gen_initial/{REPO_NAME}")
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"initial code snapshot not found: {root_dir}"
        )

    patch_files = collect_patch_files(exp_dir, genid)
    run_id = args.run_id if args.run_id is not None else f"test_gen_{genid}"

    print(f"Experiment : {exp_dir}")
    print(f"Generation : gen_{genid}")
    print(f"Domain     : {domain}")
    print(f"Base code  : {root_dir}")
    print(f"Patches    : {len(patch_files)}")
    for patch in patch_files:
        print(f"  - {patch}")
    print(f"Output     : {os.path.join(exp_dir, 'test_evals', run_id)}")
    print()

    from domains.run_eval import run_eval

    run_eval(
        output_dir=os.path.join(exp_dir, "test_evals"),
        domain=domain,
        run_id=run_id,
        num_samples=args.num_samples,
        num_workers=args.num_workers,
        subset=get_domain_test_subset(domain),
        patch_files=patch_files,
        copy_root_dir=root_dir,
    )

    output_dir = os.path.join(exp_dir, "test_evals", run_id)
    score = read_score(os.path.join(output_dir, domain))
    print()
    print(f"Test score for gen_{genid} on {domain}: {score}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()