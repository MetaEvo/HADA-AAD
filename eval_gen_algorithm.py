#!/usr/bin/env python3
"""Export one HADA generation's algorithm code and score it on the test split.

Two independent steps, selectable with --export / --eval (both by default):

1. `--export`: rebuild the algorithm source of `gen_<n>` by applying the
   recursively inherited patches (`<domain>_eval/agent_evals/task_agent_patch.diff`
   plus every ancestor patch) on top of the experiment's `gen_initial/hada`
   snapshot, then copy the result to `<out_dir>/<run_name>/metabbo/`.

2. `--eval`: run that same patch stack inside Docker on the held-out test
   split with an explicit seed list (default 42..51) and write the score to
   `<out_dir>/<run_name>/test_eval/`.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from domains.evaluation import training_epochs
from utils.constants import REPO_NAME
from utils.domain_utils import get_domain_test_subset
from utils.gl_utils import get_patch_files

SUPPORTED_DOMAINS = ["bbob_unconstrained", "bbob_constrained", "metabox_mo"]
ALGORITHM_DIRS = ["metabbo/"]

SPLIT_OUTPUT_DIR = {
    "train": "{test_eval_dir}_train",
    "train5": "{test_eval_dir}_train5",
    "validate": "{test_eval_dir}_validate",
    "test": "{test_eval_dir}",
}


def parse_seeds(text):
    text = text.strip()
    if "-" in text and "," not in text:
        start, end = text.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(s.strip()) for s in text.split(",") if s.strip()]


def resolve_paths(gen_dir):
    """Return (exp_dir, genid, gen_path) from a path like .../gen_13."""
    gen_path = os.path.abspath(gen_dir)
    if not os.path.isdir(gen_path):
        raise FileNotFoundError(f"generation folder not found: {gen_path}")
    name = os.path.basename(gen_path)
    if not name.startswith("gen_"):
        raise ValueError(
            f"expected a folder named gen_<n> or gen_initial, got: {name}"
        )
    exp_dir = os.path.dirname(gen_path)
    genid = name[len("gen_"):]
    return exp_dir, genid, gen_path


def detect_domain(gen_path):
    """Detect the domain from the `<domain>_eval*` folders of a generation."""
    candidates = []
    for name in os.listdir(gen_path):
        if not name.endswith("_eval") and "_eval_" not in name:
            continue
        if not os.path.isdir(os.path.join(gen_path, name)):
            continue
        domain = name.split("_eval")[0]
        if domain in SUPPORTED_DOMAINS and domain not in candidates:
            candidates.append(domain)
    if not candidates:
        raise ValueError(
            f"could not detect a supported domain in {gen_path}; "
            f"pass --domain explicitly (supported: {SUPPORTED_DOMAINS})"
        )
    if len(candidates) > 1:
        raise ValueError(
            f"multiple domains detected in {gen_path}: {candidates}; pass --domain explicitly"
        )
    return candidates[0]


def collect_patch_files(exp_dir, genid):
    """Patches of this generation plus all ancestors, oldest first."""
    patches = get_patch_files(exp_dir, genid)
    for patch in patches:
        if not os.path.exists(patch):
            raise FileNotFoundError(f"recorded patch file is missing: {patch}")
    return patches


def parse_first_patch_target(patch_files):
    """(path, a-side blob) of the first algorithm hunk in the patch stack."""
    for patch_file in patch_files:
        with open(patch_file) as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("diff --git"):
                continue
            if not any(f"a/{d}" in line and f"b/{d}" in line for d in ALGORITHM_DIRS):
                continue
            path = line.split(" b/")[0].split(" a/", 1)[1]
            if i + 1 < len(lines) and lines[i + 1].startswith("index "):
                return path, lines[i + 1].split()[1].split("..")[0]
    return None, None


def get_git_commit_hash_of(path):
    """Blob hash of a file in the working tree."""
    proc = subprocess.run(
        ["git", "hash-object", path], cwd=PROJECT_ROOT,
        capture_output=True, text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def resolve_base_snapshot(exp_dir, patch_files):
    """Pick the code baseline whose blob matches the first patch's `a` side.

    The snapshot under `gen_initial/hada` may have been rewritten by later
    container runs, and the checked-out code may carry local edits, so the
    candidate that matches the recorded patch is chosen instead of assuming
    a fixed location.
    """
    target, expected = parse_first_patch_target(patch_files)
    if not target or not expected:
        snapshot = os.path.join(exp_dir, "gen_initial", REPO_NAME)
        if not os.path.isdir(snapshot):
            raise FileNotFoundError(f"initial code snapshot not found: {snapshot}")
        return snapshot

    candidates = [
        ("working tree", PROJECT_ROOT),
        ("gen_initial snapshot", os.path.join(exp_dir, "gen_initial", REPO_NAME)),
    ]
    checked = []
    for label, root in candidates:
        path = os.path.join(root, target)
        if not os.path.exists(path):
            checked.append(f"  {label}: {path} (missing)")
            continue
        digest = get_git_commit_hash_of(path)
        if digest and digest.startswith(expected):
            print(f"Baseline matched: {label} ({digest[:7]})")
            return root
        checked.append(f"  {label}: {digest[:7] if digest else 'unreadable'}")

    raise RuntimeError(
        f"no baseline matches the patch stack for {target}:\n"
        f"  expected a-side blob: {expected}\n"
        + "\n".join(checked)
        + "\nNeither the working tree nor the gen_initial snapshot reproduces the "
        "code these patches were recorded against. Restore that revision first."
    )


def verify_baseline(base_snapshot, patch_files):
    """Confirm the chosen baseline still matches the first patch's `a` blob."""
    target, expected = parse_first_patch_target(patch_files)
    if not target or not expected:
        return
    actual = get_git_commit_hash_of(os.path.join(base_snapshot, target))
    if actual and not actual.startswith(expected):
        raise RuntimeError(
            f"baseline mismatch for {target}:\n"
            f"  expected a-side blob: {expected}\n"
            f"  baseline has blob   : {actual}"
        )
    print(f"Baseline verified: {target} == {expected[:7]}")
    print()


def filter_algorithm_hunks(patch_str, include_dirs=ALGORITHM_DIRS):
    """Keep only diff blocks that touch the algorithm source directories.

    Hyper-agent patches rewrite prompt/meta files (task_agent.py, findings.md,
    hada_ext_*.md, ...) which are irrelevant here and cannot be replayed onto
    the snapshot without conflicts. Only the algorithm hunks matter.
    """
    blocks = []
    keep = False
    for line in patch_str.splitlines():
        if line.startswith("diff --git"):
            keep = any(f"a/{d}" in line and f"b/{d}" in line for d in include_dirs)
        if not blocks:
            blocks.append([])
        if keep:
            blocks[-1].append(line)
    text = "\n".join("\n".join(b) for b in blocks if b)
    return text + "\n" if text.strip() else ""


def build_merged_baseline(base_snapshot, patch_files, merged_root):
    """Snapshot of `base_snapshot` with the whole patch chain already applied.

    The container applies patches one by one with `patch -f`, which resolves
    fuzz/offset loosely and aborts as soon as a hunk's context no longer
    matches. A child generation's hunks are recorded against its parent's
    state, so replaying them straight onto the baseline only works by
    accident. Pre-applying the chain here yields exactly the code the child
    was evaluated against; the container then starts from that state with no
    patches left to apply.

    The snapshot excludes `.git`, but downstream steps (commit_repo and the
    later reset) expect an initialized repository, so initialize and commit
    one here.
    """
    if os.path.exists(merged_root):
        shutil.rmtree(merged_root)
    shutil.copytree(
        base_snapshot,
        merged_root,
        ignore=shutil.ignore_patterns(
            ".git", "outputs", "algorithm_result", "__pycache__", "venv_*", "*.orig", "*.rej"
        ),
    )
    for cmd in (
        ["git", "init"],
        ["git", "add", "-A"],
        ["git", "-c", "user.name=hada", "-c", "user.email=hada@example.com",
         "commit", "-m", "baseline snapshot"],
    ):
        proc = subprocess.run(cmd, cwd=merged_root, capture_output=True, text=True)
        if proc.returncode != 0:
            shutil.rmtree(merged_root, ignore_errors=True)
            raise RuntimeError(
                f"git setup failed in merged snapshot ({' '.join(cmd)}):\n"
                f"{(proc.stdout + proc.stderr).strip()}"
            )

    applied = []
    for index, patch_file in enumerate(patch_files):
        with open(patch_file) as f:
            filtered = filter_algorithm_hunks(f.read())
        if not filtered.strip():
            continue
        patch_copy = os.path.join(merged_root, f".tmp_chain_patch_{index:02d}.diff")
        with open(patch_copy, "w") as f:
            f.write(filtered)
        proc = subprocess.run(
            ["patch", "-p1", "-f", "-i", patch_copy],
            cwd=merged_root,
            capture_output=True,
            text=True,
        )
        os.remove(patch_copy)
        if proc.returncode != 0:
            output = (proc.stdout + proc.stderr).strip()
            shutil.rmtree(merged_root, ignore_errors=True)
            raise RuntimeError(f"patch chain failed at {patch_file}:\n{output}")
        applied.append(patch_file)

    return merged_root, applied


def cleanup_staging(staging_dir):
    """Remove the staging tree, tolerating root-owned files left by the container."""
    def on_error(func, path, exc_info):
        try:
            os.chmod(os.path.dirname(path), 0o777)
            os.chmod(path, 0o777)
            func(path)
        except Exception:
            pass

    shutil.rmtree(staging_dir, onerror=on_error)
    if os.path.exists(staging_dir):
        subprocess.run(
            ["sudo", "-n", "rm", "-rf", staging_dir],
            capture_output=True,
            text=True,
        )
    if os.path.exists(staging_dir):
        print(f"Warning: could not remove staging dir {staging_dir}")


def read_multi_seed_report(test_eval_dir, domain):
    report_path = os.path.join(test_eval_dir, domain, "multi_seed_report.json")
    if not os.path.exists(report_path):
        report_path = os.path.join(test_eval_dir, "multi_seed_report.json")
    if not os.path.exists(report_path):
        return None
    with open(report_path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Export one generation's algorithm code and score it on the test split."
    )
    parser.add_argument(
        "--gen_dir",
        type=str,
        required=True,
        help="Generation folder, e.g. outputs/generate_xxx/gen_13",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        choices=SUPPORTED_DOMAINS,
        help="Domain to evaluate; auto-detected from the generation folder when omitted",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="algorithm_result",
        help="Where the exported code and test scores are written (default: algorithm_result)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Folder name under --out_dir (default: <exp>_gen_<n>)",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="test",
        help="Comma-separated splits to score with one trained model (default: test)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42-51",
        help="Test-seed list, 'start-end' or comma-separated (default: 42-51)",
    )
    parser.add_argument(
        "--validate_seeds",
        type=str,
        default="42-46",
        help="Seed list used for the validate split (default: 42-46)",
    )
    parser.add_argument(
        "--train_seeds",
        type=str,
        default="42",
        help="Seed list used for the train split (default: 42)",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Training epochs (10 with test, 5 for proxy evaluation)",
    )
    parser.add_argument(
        "--train5_epochs",
        type=int,
        default=5,
        help="Epochs used for the extra `train5` split (default: 5)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=5, help="Parallel workers inside the container"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of test problems to evaluate, -1 for all",
    )
    parser.add_argument("--export_only", action="store_true", help="Only export the code")
    parser.add_argument("--eval_only", action="store_true", help="Only run the test evaluation")
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow overwriting an existing result folder"
    )
    args = parser.parse_args()

    if args.export_only and args.eval_only:
        parser.error("--export_only and --eval_only are mutually exclusive")

    os.chdir(PROJECT_ROOT)

    exp_dir, genid, gen_path = resolve_paths(args.gen_dir)
    domain = args.domain or detect_domain(gen_path)
    run_name = args.run_name or f"{os.path.basename(exp_dir)}_{os.path.basename(gen_path)}"

    out_root = os.path.abspath(args.out_dir)
    run_dir = os.path.join(out_root, run_name)
    if os.path.exists(run_dir) and not args.overwrite:
        parser.error(
            f"{run_dir} already exists; pass --overwrite or choose another --run_name"
        )

    patch_files = collect_patch_files(exp_dir, genid)
    seeds = parse_seeds(args.seeds)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = [s for s in splits if s not in ("train", "train5", "validate", "test")]
    if unknown:
        parser.error(f"unknown split(s): {unknown}")
    if not splits:
        parser.error("At least one split is required")
    args.num_epochs = training_epochs(splits, args.num_epochs)

    epochs_for = {
        "train": args.num_epochs,
        "train5": args.train5_epochs,
        "validate": args.num_epochs,
        "test": args.num_epochs,
    }
    epochs = max(epochs_for[s] for s in splits)

    print(f"Experiment  : {exp_dir}")
    print(f"Generation  : gen_{genid}")
    print(f"Domain      : {domain}")
    base_snapshot = resolve_base_snapshot(exp_dir, patch_files)
    print(f"Base code   : {base_snapshot}")
    print(f"Patches     : {len(patch_files)} (generation + ancestors)")
    for patch in patch_files:
        print(f"  - {patch}")
    print(f"Seeds       : {seeds}")
    print(f"Splits      : {splits}")
    print(f"Epochs      : {args.num_epochs}")
    print(f"Output      : {run_dir}")
    print()

    verify_baseline(base_snapshot, patch_files)

    staging_dir = tempfile.mkdtemp(prefix="hada_test_eval_")
    merged_snapshot = None
    try:
        merged_snapshot, applied = build_merged_baseline(
            base_snapshot, patch_files, os.path.join(staging_dir, "merged")
        )
        print(f"Patch chain applied: {len(applied)}")
        for patch_file in applied:
            print(f"    {os.path.basename(patch_file)} from {os.path.dirname(patch_file)}")
        print()

        if not args.eval_only:
            dest_dir = os.path.join(run_dir, "code")
            if os.path.exists(dest_dir) and args.overwrite:
                shutil.rmtree(dest_dir)
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copytree(
                os.path.join(merged_snapshot, ALGORITHM_DIRS[0].rstrip("/")),
                os.path.join(dest_dir, ALGORITHM_DIRS[0].rstrip("/")),
            )
            print(f"Exported algorithm code to: {os.path.join(dest_dir, ALGORITHM_DIRS[0].rstrip('/'))}")
            print(f"Patches applied: {len(applied)}")
            print()

        if not args.export_only:
            test_eval_dir = os.path.join(run_dir, "test_eval")
            eval_runs_dir = os.path.join(run_dir, "eval_runs")
            if os.path.exists(eval_runs_dir) and args.overwrite:
                shutil.rmtree(eval_runs_dir)
            print(f"Running splits {splits} with seeds {seeds} ...")
            from domains.run_eval import run_eval

            split_seeds = {}
            for split in splits:
                split_seeds[split] = {
                    "train": parse_seeds(args.train_seeds),
                    "train5": parse_seeds(args.train_seeds),
                    "validate": parse_seeds(args.validate_seeds),
                    "test": parse_seeds(args.seeds),
                }["train" if split == "train5" else split]

            main_splits = [s for s in splits if s != "train5"]

            def run_and_collect(run_id, harness_splits, epochs, dest_names):
                run_eval(
                    output_dir=staging_dir,
                    domain=domain,
                    run_id=run_id,
                    num_samples=args.num_samples,
                    num_workers=args.num_workers,
                    subset=get_domain_test_subset(domain),
                    patch_files=[],
                    copy_root_dir=merged_snapshot,
                    split=harness_splits[0],
                    num_epochs=epochs,
                    eval_splits=harness_splits,
                    seeds_by_split={
                        name: split_seeds[dest] for name, dest in zip(harness_splits, dest_names)
                    },
                )
                staged_run = os.path.join(staging_dir, run_id)
                staged_eval = os.path.join(staged_run, domain)
                for harness_split, dest_name in zip(harness_splits, dest_names):
                    staged_split = (
                        staged_eval if harness_split == "test"
                        else f"{staged_eval}_{harness_split}"
                    )
                    if not os.path.isfile(os.path.join(staged_split, "report.json")):
                        raise FileNotFoundError(f"Missing {dest_name} report in {staged_split}")
                    dest_path = SPLIT_OUTPUT_DIR[dest_name].format(
                        test_eval_dir=test_eval_dir
                    )
                    if os.path.exists(dest_path):
                        shutil.rmtree(dest_path)
                    shutil.copytree(staged_split, dest_path)
                log_path = os.path.join(staged_run, "run_eval.log")
                if os.path.exists(log_path):
                    os.makedirs(eval_runs_dir, exist_ok=True)
                    log_dest = os.path.join(eval_runs_dir, f"run_eval_{run_id}.log")
                    shutil.copy2(log_path, log_dest)

            if main_splits:
                run_and_collect("test_eval", main_splits, args.num_epochs, main_splits)
            if "train5" in splits:
                run_and_collect("test_eval_train5", ["train"], args.train5_epochs,
                                ["train5"])
            print()
            for split in splits:
                split_dir = SPLIT_OUTPUT_DIR[split].format(
                    test_eval_dir=test_eval_dir
                )
                report = read_multi_seed_report(split_dir, domain)
                if report is None:
                    print(f"[{split}] No multi_seed_report.json produced; check the container logs.")
                    continue
                print(f"[{split}] seeds={report.get('seeds')}")
                print(f"[{split}] per-seed means : {report.get('per_seed_means')}")
                print(f"[{split}] mean over seeds: {report.get('overall_mean_score')}")
                print(f"[{split}] std over seeds : {report.get('overall_std_score')}")
                print(f"[{split}] results        : {split_dir}")
    except Exception:
        staged_run = os.path.join(staging_dir, "test_eval")
        log_path = os.path.join(staged_run, "run_eval.log")
        print()
        print(f"Staging dir kept for inspection: {staging_dir}")
        if os.path.exists(log_path):
            print(f"--- tail of {log_path} ---")
            with open(log_path) as f:
                for line in f.read().splitlines()[-60:]:
                    print(line)
        raise
    finally:
        if os.path.exists(staging_dir):
            cleanup_staging(staging_dir)


if __name__ == "__main__":
    main()