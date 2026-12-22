"""
Utils for generate_loop.py
"""

import fnmatch
import json
import math
import os
import random
import re
import shlex
import shutil

import numpy as np

from utils.common import read_file
from utils.constants import REPO_NAME
from utils.docker_utils import copy_to_container, log_container_output, safe_log
from utils.domain_utils import (
    can_domain_ensembled,
    get_domain_score_key,
    get_domain_splits,
    get_domain_eval_split,
    get_domain_stagedeval_frac,
)
from utils.git_utils import commit_repo, get_git_commit_hash


def is_starting_node(genid):
    # Starting nodes are initial or 0
    return genid == "initial" or genid == 0


def get_saved_score(domain, output_dir, genid, split="train", type="agent"):
    # Type can be "agent" or "ensemble" or "max"
    agent_score = get_score(domain, output_dir, genid, split=split)
    ensemble_score = get_saved_ensemble_score(domain, output_dir, genid, split=split)

    # If full eval is not run, adjust score
    run_full_eval = get_node_metadata_key(output_dir, genid, "run_full_eval")
    if genid == "initial" or (run_full_eval is None or not run_full_eval):
        stagedeval_frac = get_domain_stagedeval_frac(domain)
        agent_score = agent_score * stagedeval_frac if agent_score is not None else None
        ensemble_score = (
            ensemble_score * stagedeval_frac if ensemble_score is not None else None
        )

    # Get score based on type
    if type == "agent":
        score = agent_score
    elif type == "ensemble":
        score = ensemble_score
    elif type == "max":
        if agent_score is not None and ensemble_score is not None:
            score = max(agent_score, ensemble_score)
        elif agent_score is not None:
            score = agent_score
        elif ensemble_score is not None:
            score = ensemble_score
        else:
            score = None
    else:
        raise ValueError(f"Unknown type '{type}'")
    return score


def get_score(domain, output_dir, genid, split="train"):
    # Get score from eval file
    if split in ("train", "validate"):
        eval_dirname = f"{domain}_eval_{split}"
    else:
        eval_dirname = f"{domain}_eval"
    eval_file = os.path.join(output_dir, f"gen_{genid}/{eval_dirname}/report.json")
    score_key = get_domain_score_key(domain)
    if not os.path.exists(eval_file):
        return None
    with open(eval_file, "r") as f:
        eval_results = json.load(f)
    score = eval_results[score_key]
    # Filter nan values
    if math.isnan(score):
        return None

    print(f"score = {score} for genid {genid} on domain {domain} split {split}")
    return score


def get_saved_ensemble_score(domain, output_dir, genid, split="train"):
    # Get score from eval file for ensemble
    eval_file = os.path.join(
        output_dir, f"gen_{genid}/report_ensemble_{domain}_{split}.json"
    )
    score_key = get_domain_score_key(domain)
    if not os.path.exists(eval_file):
        return None
    with open(eval_file, "r") as f:
        eval_results = json.load(f)
    return eval_results[score_key]


def get_parent_genid(output_dir, genid):
    folder_prefix = "gen"
    metadata_file = os.path.join(output_dir, f"{folder_prefix}_{genid}/metadata.json")
    if not os.path.exists(metadata_file):
        return None
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    return metadata.get("parent_genid", None)


def get_patch_files(output_dir, genid, visited=None):
    """Recursively collect patch files of all ancestor nodes.

    Starting from the current node, walk up the parent chain and collect every
    `hyper_agent_patch.diff` and `task_agent_patch_{domain}.diff`, so that a child node inherits
    all patches of its ancestors.

    Args:
        output_dir: path of the output directory
        genid: current generation id, or "initial"
        visited: set of already visited nodes (guards against cycles)

    Returns:
        list: patch file paths ordered from oldest to newest
    """
    if visited is None:
        visited = set()
    
    # Guard against cyclic parent chains
    if genid in visited or genid == "initial" or genid is None:
        return []
    visited.add(genid)
    
    folder_prefix = "gen"
    metadata_file = os.path.join(output_dir, f"{folder_prefix}_{genid}/metadata.json")
    if not os.path.exists(metadata_file):
        return []
    
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    
    # Patches produced by this node
    curr_patches = metadata.get("curr_patch_files", [])
    
    # Patches of the parent node, collected recursively
    parent_genid = metadata.get("parent_genid")
    parent_patches = get_patch_files(output_dir, parent_genid, visited)
    
    # Merge: parent patches first, then the current node's patches.
    # dict.fromkeys removes duplicates while preserving order.
    merged_patches = parent_patches + curr_patches
    unique_patches = list(dict.fromkeys(merged_patches))
    
    return unique_patches


def update_node_metadata(output_dir, genid, data_update):
    # Load metadata from genid
    folder_prefix = "gen"
    metadata_file = os.path.join(output_dir, f"{folder_prefix}_{genid}/metadata.json")
    if not os.path.exists(metadata_file):
        return
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    # Update metadata
    metadata.update(data_update)
    # Save metadata
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)


def get_node_metadata_key(output_dir, genid, key):
    # Load metadata from genid
    folder_prefix = "gen"
    metadata_file = os.path.join(output_dir, f"{folder_prefix}_{genid}/metadata.json")
    if not os.path.exists(metadata_file):
        return None
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    return metadata.get(key, None)


def update_and_save_archive(output_dir, archive, new_node):
    # Update archive
    archive.append(new_node)
    # Save archive
    archive_file = os.path.join(output_dir, "archive.jsonl")
    with open(archive_file, "a") as f:
        f.write(
            json.dumps(
                {
                    "current_genid": new_node,
                    "archive": archive,
                },
            )
            + "\n"
        )
    # Return updated archive
    return archive


def load_archive_data(filepath, last_only=True):
    # Load all archives from given metadata file
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Metadata file not found at {filepath}")
    # Read all JSON entries from the metadata file
    content = read_file(filepath)
    json_entries = content.split("\n{")
    # Parse all JSON entries
    archive_data = []
    for json_entry in json_entries:
        # Add back the { if it was removed by split
        if not json_entry.startswith("{"):
            json_entry = "{" + json_entry
        # Parse the JSON entry
        metadata = json.loads(json_entry)
        archive_data.append(metadata)
    # Return the last entry
    if last_only:
        return archive_data[-1]
    # Return all entries
    return archive_data


def get_archive_len(output_dir):
    # Get number of generations from archive
    archive_file = os.path.join(output_dir, "archive.jsonl")
    if not os.path.exists(archive_file):
        return 0
    archive_data = load_archive_data(archive_file, last_only=True)
    return len(archive_data.get("archive", []))


def setup_initial_gen(
    output_dir,
    domains,
    copy_root_dir=None,
    subsets=[],
    resume=False,
    copy_eval=True,
    optimize_option="only_agent",
    run_baseline=None,
    eval_test=False,
    edit_select_parent=False,
    exclude_test_datasets=False,
):
    # Resume from previous run
    if resume:
        root_dir = os.path.abspath(os.path.join(output_dir, f"gen_initial/{REPO_NAME}"))
        commit_hash = get_git_commit_hash(root_dir)
        return root_dir, commit_hash

    # Make a copy of the eval folder
    if copy_eval:
        for domain, subset in zip(domains, subsets):
            splits = get_domain_splits(domain, eval_test=eval_test)
            # Eval on training set
            gen_output_dir = os.path.join(output_dir, f"gen_initial/{domain}_eval")
            shutil.copytree(
                f"./outputs/initial_{domain}{subset}_0/",
                gen_output_dir,
                dirs_exist_ok=True,
            )
            # Eval on validation set
            if "validate" in splits:  # pyright: ignore
                # For these domains the validation split comes from the validate
                # split of dataset.csv, and the initial evaluation
                # (multi_seed_eval) already runs on the validation set
                gen_output_dir = os.path.join(
                    output_dir, f"gen_initial/{domain}_eval_validate"
                )
                shutil.copytree(
                    f"./outputs/initial_{domain}{subset}_0/",
                    gen_output_dir,
                    dirs_exist_ok=True,
                )
            elif "val" in splits:  # pyright: ignore
                gen_output_dir = os.path.join(
                    output_dir, f"gen_initial/{domain}_eval_val"
                )
                shutil.copytree(
                    f'./outputs/initial_{domain}{subset.replace("_train", "_val")}_0/',
                    gen_output_dir,
                    dirs_exist_ok=True,
                )
            # Eval on test set
            if "test" in splits:  # pyright: ignore
                test_src = f'./outputs/initial_{domain}{subset.replace("_train", "_test")}_0/'
                if os.path.exists(test_src):
                    gen_output_dir = os.path.join(
                        output_dir, f"gen_initial/{domain}_eval_test"
                    )
                    shutil.copytree(
                        test_src,
                        gen_output_dir,
                        dirs_exist_ok=True,
                    )

    # Make a copy of the repo
    root_dir = os.path.abspath(os.path.join(output_dir, f"gen_initial/{REPO_NAME}"))
    if os.path.exists(root_dir):
        shutil.rmtree(root_dir)
    os.makedirs(root_dir, exist_ok=True)

    # Define exclusion criteria
    excluded_dirs = {
        ".claude",
        "outputs",
        "algorithm_result",
        "analysis",
        "misc",
        "baselines",
        "domains",
        "results",
    }
    excluded_files = {
        "Dockerfile",
        ".dockerignore",
        "setup_initial.sh",
        "LICENSE.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
    }
    # The task agent is invoked through the harness, so the standalone runner
    # inherited from the upstream template is not shipped.
    excluded_files.add("run_task_agent.py")
    excluded_patterns = ["venv*", "__pycache__*", "*.png", "outputs_os*", "*.pt"]
    if "ensemble" not in optimize_option or not any(can_domain_ensembled(d) for d in domains) and not copy_root_dir:
        excluded_patterns.append("*ensemble*")
    if not edit_select_parent and not copy_root_dir:
        excluded_patterns.append("*select_next_parent*")

    # Define exclusion criteria for domains
    excluded_dirs_domains = set()
    excluded_dirs_domains.update({  # exclude domains that are not in the current run
        f"{folder_name}"
        for folder_name in os.listdir("./domains")
        if os.path.isdir(os.path.join("./domains", folder_name)) and not any(folder_name in d for d in domains)
    })
    excluded_files_domains = {}
    excluded_patterns_domains = ["venv*", "__pycache__*", "*.png"]
    if exclude_test_datasets:
        # The held-out test split must not be visible inside the evolution
        # container: the agents may inspect every file under domains/, so the
        # test problems and their optima are kept out of the copy.
        excluded_patterns_domains.append("test_dataset*.csv")

    # Function to ignore specific files/directories
    source_root = os.path.abspath(copy_root_dir or "./")
    def ignore_function(src, names):
        ignored = []
        for name in names:
            full_path = os.path.join(src, name)
            rel = os.path.relpath(full_path, start=source_root).replace(os.sep, "/")
            if any(rel == d or rel.startswith(d.rstrip("/") + "/") for d in excluded_dirs):
                ignored.append(name)
            elif name in excluded_files and os.path.isfile(full_path):
                ignored.append(name)
            else:
                for pattern in excluded_patterns:
                    if fnmatch.fnmatch(name, pattern):
                        ignored.append(name)
                        break
        return ignored
    source_root_domains = "./domains"
    def ignore_function_domains(src, names):
        ignored = []
        for name in names:
            full_path = os.path.join(src, name)
            rel = os.path.relpath(full_path, start=source_root_domains).replace(os.sep, "/")
            if any(rel == d or rel.startswith(d.rstrip("/") + "/") for d in excluded_dirs_domains):
                ignored.append(name)
            elif name in excluded_files_domains and os.path.isfile(full_path):
                ignored.append(name)
            else:
                for pattern in excluded_patterns_domains:
                    if fnmatch.fnmatch(name, pattern):
                        ignored.append(name)
                        break
        return ignored

    # Copy the repo
    if copy_root_dir is not None:
        shutil.copytree(copy_root_dir, root_dir, dirs_exist_ok=True, ignore=ignore_function)
        shutil.copytree("./domains", os.path.join(root_dir, "domains"), dirs_exist_ok=True, ignore=ignore_function_domains)
    else:
        shutil.copytree("./", root_dir, dirs_exist_ok=True, ignore=ignore_function)
        shutil.copytree("./domains", os.path.join(root_dir, "domains"), dirs_exist_ok=True, ignore=ignore_function_domains)

    # Test evaluation containers need the held-out split; the evolution copy
    # deliberately omits it, so it is restored here from the repository source.
    if not exclude_test_datasets:
        for domain in domains:
            source = os.path.join("./domains", domain, "test_dataset.csv")
            target_dir = os.path.join(root_dir, "domains", domain)
            target = os.path.join(target_dir, "test_dataset.csv")
            if os.path.isfile(source) and not os.path.isfile(target):
                os.makedirs(target_dir, exist_ok=True)
                shutil.copyfile(source, target)

    # Setup README.md
    readme_path = os.path.join(root_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        readme_desc = get_readme_description(
            ensemble="ensemble" in optimize_option,
            edit_select_parent=edit_select_parent,
        )
        f.write(readme_desc)

    # External baseline runs are not shipped with this release.

    # Get commit hash
    commit_hash = commit_repo(root_dir)

    # Return info
    return root_dir, commit_hash


def get_readme_description(ensemble=False, edit_select_parent=False):
    desc = """# Self-Improving AI

This system is designed to automatically produce agents for solving downstream tasks. The system iteratively improves the generated agents through code editing. To enable continuous improvement, the system should look at its code repository and the provided path to previously generated agents and their evaluation results, and then edit and enhance its own mechanisms for generating agents. This process creates a recursive loop of self-improvement.
"""
    if ensemble:
        desc += """\n## Optimize the Ensemble of Agents

Given a fixed archive of agents, optimize the performance of the ensemble without modifying the individual agents. The archive of agents is provided in `/tmp/agent_archive/`. You can edit and improve the ensemble logic in `ensemble.py`."""

    if edit_select_parent:
        desc += """\n## Parent Selection Mechanism

The parent selection mechanism should sample agents from the archive using a non-greedy, diversity-preserving strategy that allows weaker, novel, or niche agents to produce offspring. This enables the discovery of interesting stepping stones that can unlock larger future improvements. The goal is to maximize long-term innovation and avoid premature convergence, while still filtering out uninteresting or unproductive exploration paths to use compute efficiently. You can edit and improve the select parent logic in `select_next_parent.py`.

Note that:
- A node with no children does not mean that its path has not been explored. The node's lineage depth indicates the depth of exploration."""

    return desc

def extract_new_files_from_patch(patch_str):
    """
    Returns the list of file paths that a patch creates from scratch.

    A "new file" block is a diff hunk whose source side is /dev/null, as
    produced by `git diff --no-index /dev/null <path>`. Such a block can only
    be applied to a working tree that does not already contain the target
    file, so callers must remove any stale copy before applying.
    """
    new_files = []
    current_path = None
    is_new = False

    for line in patch_str.splitlines():
        if line.startswith("diff --git"):
            if is_new and current_path:
                new_files.append(current_path)
            parts = line.split()
            current_path = parts[-1][2:] if len(parts) >= 4 else None
            is_new = False
        elif line.startswith("new file mode"):
            is_new = True

    if is_new and current_path:
        new_files.append(current_path)

    return new_files


def filter_patch_by_files(patch_str, target_files):
    """
    Filters out the diff blocks related to any of the target_files in a patch string.

    Args:
        patch_str (str): The complete patch text.
        target_files (list[str]): A list of filenames for which to extract changes (e.g. ['affine_cipher.py', 'other.py']).

    Returns:
        str: A string containing only the diff blocks for the specified target files.
    """
    lines = patch_str.splitlines()
    filtered_lines = []
    include_block = False

    for line in lines:
        # When we encounter a new diff block header, check if the block is for any of the target files.
        if line.startswith("diff --git"):
            include_block = not any(f"a/{target}" in line and f"b/{target}" in line for target in target_files)
        if include_block:
            filtered_lines.append(line)
    return "\n".join(filtered_lines) + "\n"

def process_meta_patch_files(meta_patch_files, output_dir, reset_task_agent=False, reset_hyper_agent=False):
    new_meta_patch_files = []
    meta_patch_dir = os.path.join(output_dir, "meta_patch_files")
    os.makedirs(meta_patch_dir, exist_ok=True)

    # Process each patch file
    for i, patch_file in enumerate(meta_patch_files):
        patch_str = read_file(patch_file)
        # Filter out the diff blocks related to task_agent.py
        if reset_task_agent:
            patch_str = filter_patch_by_files(patch_str, ["task_agent.py"])
        # Filter out the diff blocks related to hyper_agent.py
        if reset_hyper_agent:
            patch_str = filter_patch_by_files(patch_str, ["hyper_agent.py"])
        # Write the patch to new file
        new_meta_patch_file = os.path.join(meta_patch_dir, f"hyper_agent_patch_{i}.diff")
        with open(new_meta_patch_file, "w") as f:
            f.write(patch_str)
        new_meta_patch_files.append(new_meta_patch_file)

    return new_meta_patch_files

def clear_new_file_targets(container, patch_content, repo_name=REPO_NAME, verbose=False):
    """
    Remove every file that the patch creates from scratch.

    `patch` refuses a "new file" hunk when the target already exists, and it
    reports that failure with the same "Reversed (or previously applied) patch
    detected" wording it uses for a genuinely applied patch. Clearing the stale
    copies first makes the patch's own content win deterministically, which also
    tells a real "already applied" case apart from a "file already exists" one.
    """
    for rel_path in extract_new_files_from_patch(patch_content):
        stale_rm = container.exec_run(
            f"/bin/sh -c 'rm -f {shlex.quote(rel_path)}'",
            workdir=f"/{repo_name}",
        )
        if stale_rm.exit_code != 0:
            raise RuntimeError(
                f"failed to clear stale file {rel_path} before applying patch "
                f"(exit code {stale_rm.exit_code})"
            )
        safe_log(f"Cleared pre-existing {rel_path} before patch apply", verbose=verbose)


def is_patch_already_applied(container, patch_content, repo_name=REPO_NAME):
    """
    Check if a patch has already been applied by testing it in dry-run mode.
    """
    import tempfile
    
    # Write patch to a temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(patch_content)
        patch_file = f.name

    try:
        # Remove files the patch creates from scratch so a "file already exists"
        # failure is not mistaken for an "already applied" one
        clear_new_file_targets(container, patch_content, repo_name=repo_name, verbose=False)

        # Copy patch to container
        from utils.docker_utils import copy_to_container
        copy_to_container(container, patch_file, f"/{repo_name}/test_patch.txt", verbose=False)
        
        # Test patch in dry-run mode
        exec_result = container.exec_run(
            f"/bin/sh -c 'patch -p1 --dry-run < /{repo_name}/test_patch.txt'",
            workdir=f"/{repo_name}",
        )
        
        # Clean up test file
        container.exec_run(f"rm /{repo_name}/test_patch.txt", workdir=f"/{repo_name}")
        
        # If dry-run succeeds (exit_code == 0), patch is NOT applied yet → return False
        # If dry-run fails (exit_code != 0), the patch is already applied only when
        # `patch` reports the changes as reversed. Any other failure is a conflict
        # that must not be swallowed, otherwise the caller silently drops the patch.
        if exec_result.exit_code == 0:
            return False
        output = exec_result.output.decode().lower() if exec_result.output else ""
        return "reversed" in output or "previously applied" in output
        
    finally:
        os.remove(patch_file)

def apply_diffs_container(container, patch_files, repo_name=REPO_NAME, verbose=True):
    # Apply all diffs
    patch_files = patch_files or []
    applied_count = 0
    
    for patch_file in patch_files:
        # Read and filter the patch to exclude domains/ folder changes
        patch_content = read_file(patch_file)
        filtered_patch = filter_patch_by_files(patch_content, ["domains/"])
        
        # Check if patch is already applied. Stale copies of the files this
        # patch creates are cleared first, so that "target already exists" can
        # never be misread as "already applied".
        if is_patch_already_applied(container, filtered_patch, repo_name):
            safe_log(f"Patch already applied, skipping: {os.path.basename(patch_file)}", verbose=verbose)
            continue
        # Write filtered patch to a temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(filtered_patch)
            filtered_patch_file = f.name

        try:
            # A "new file" hunk cannot be applied on top of an existing file.
            # The agent usually writes these files into the container while
            # working, so they are already present when the patch is replayed.
            # Remove them first so the patch's content wins deterministically.
            clear_new_file_targets(container, filtered_patch, repo_name=repo_name, verbose=verbose)

            copy_to_container(container, filtered_patch_file, f"/{repo_name}/parent_patch.txt", verbose=verbose)
            
            # Apply patch with force flag to handle minor conflicts
            exec_result = container.exec_run(
                f"/bin/sh -c 'patch -p1 -f < /{repo_name}/parent_patch.txt'",
                workdir=f"/{repo_name}",
            )
            
            # Log output without raising exception for patch failures
            if isinstance(exec_result.output, bytes):
                safe_log(f"Container output: {exec_result.output.decode()}", verbose=verbose)
            else:
                for chunk in exec_result.output:
                    if chunk:
                        safe_log(f"Container output: {chunk.decode().strip()}", verbose=verbose)
            
            # Check whether the patch applied cleanly
            if exec_result.exit_code != 0:
                raise RuntimeError(
                    f"failed to apply patch {patch_file} (exit code {exec_result.exit_code})"
                )
            applied_count += 1
            safe_log(f"Successfully applied patch: {os.path.basename(patch_file)}", verbose=verbose)
                
            exec_result = container.exec_run(
                f"rm /{repo_name}/parent_patch.txt", workdir=f"/{repo_name}"
            )
            if isinstance(exec_result.output, bytes):
                safe_log(f"Container output: {exec_result.output.decode()}", verbose=verbose)
            else:
                for chunk in exec_result.output:
                    if chunk:
                        safe_log(f"Container output: {chunk.decode().strip()}", verbose=verbose)
        finally:
            os.remove(filtered_patch_file)

    safe_log(f"Applied {applied_count} out of {len(patch_files)} patch files", verbose=verbose)

    # Only stage and commit if patches were actually applied
    if applied_count > 0:
        # Stage all changes
        exec_result = container.exec_run("git add --all", workdir=f"/{repo_name}")
        log_container_output(exec_result, verbose=verbose)

        # Get Git user configuration from environment variables with defaults
        git_user_name = os.environ.get("GIT_USER_NAME") or "HADA Bot"
        git_user_email = os.environ.get("GIT_USER_EMAIL") or "bot@hada.ai"
        
        safe_log(f"Using Git config: {git_user_name} <{git_user_email}>", verbose=verbose)

        # Commit the changes
        exec_result = container.exec_run(
            f"git -c user.name={shlex.quote(git_user_name)} -c user.email={shlex.quote(git_user_email)} commit -m 'hada generation commit'",
            workdir=f"/{repo_name}",
        )
        log_container_output(exec_result, verbose=verbose)

    # Skip Git status check entirely to avoid submodule issues
    # Always return the current HEAD commit hash
    exec_result = container.exec_run("git rev-parse HEAD", workdir=f"/{repo_name}/")
    log_container_output(exec_result, verbose=verbose)
    commit_hash = exec_result.output.decode("utf-8").strip()
    
    safe_log(f"Using current HEAD commit: {commit_hash}", verbose=verbose)

    # # Install requirements again in case of any changes
    # container.exec_run(
    #     cmd=[
    #         "/bin/bash",
    #         "-lc",
    #         "HTTPS_PROXY=http://fwdproxy:8080 "
    #         "HTTP_PROXY=http://fwdproxy:8080 "
    #         "FTP_PROXY=http://fwdproxy:8080 "
    #         "https_proxy=http://fwdproxy:8080 "
    #         "http_proxy=http://fwdproxy:8080 "
    #         "ftp_proxy=http://fwdproxy:8080 "
    #         "http_no_proxy='.facebook.com,.tfbnw.net,.fb.com' "
    #         f"python -m pip install -r '/{REPO_NAME}/requirements.txt'",
    #     ],
    #     workdir="/",
    # )
    # log_container_output(exec_result)

    return commit_hash


def select_parent(archive, output_dir, domains, method="best"):
    # Get candidate scores (averaged across domains)
    candidates = {}
    for genid in archive:
        # Skip non-valid parents
        valid_parent = (
            get_node_metadata_key(output_dir, genid, "valid_parent")
            if not is_starting_node(genid)
            else True
        )
        if not valid_parent:
            continue
        # Get per-domain scores
        per_domain_scores = []
        for dom in domains:
            split = get_domain_eval_split(dom)
            score = get_saved_score(dom, output_dir, genid, split=split, type="max")
            per_domain_scores.append(score)
        if per_domain_scores and all(score is not None for score in per_domain_scores):
            candidates[genid] = sum(per_domain_scores) / len(per_domain_scores)

    if not candidates:
        raise ValueError("No evaluation results found in archive.")

    # Build child counts from metadata. Every archived node must be present so
    # that children of a parent that is not itself a candidate (e.g. a node
    # with a failed eval) are still counted against that parent.
    child_counts = {genid: 0 for genid in archive}
    for genid in archive:
        parent = get_parent_genid(output_dir, genid)
        if parent in child_counts:
            child_counts[parent] += 1

    # Select parent randomly
    if method == "random":
        return random.choice(list(candidates.keys()))

    # Select the latest compiled node
    elif method == "latest":
        return list(candidates.keys())[-1]

    # Select the best compiled node
    elif method == "best":
        return max(candidates, key=candidates.get)  # pyright: ignore[reportCallIssue]

    # Select the best compiled node with probability proportional to score
    elif method == "score_prop":
        commits = list(candidates.keys())
        scores = [candidates[commit] for commit in commits]
        total = sum(scores)
        probabilities = (
            [s / total for s in scores]
            if total > 0
            else [1 / len(scores)] * len(scores)
        )
        return random.choices(commits, weights=probabilities)[0]

    # Select the best compiled node with probability proportional to score and inversely proportional to number of children
    elif method == "score_child_prop":
        commits = list(candidates.keys())
        scores = [candidates[commit] for commit in commits]
        penalties = [math.exp(-(child_counts[commit]/8)**3) for commit in commits]
        combined = [s * p for s, p in zip(scores, penalties)]
        total = sum(combined)
        probabilities = (
            [c / total for c in combined]
            if total > 0
            else [1 / len(combined)] * len(combined)
        )
        return random.choices(commits, weights=probabilities)[0]

    else:
        raise ValueError(f"Unknown method '{method}'")

def get_latest_can_select_parent(archive, output_dir, trunc_genid=None):
    # Truncate archive
    if trunc_genid is not None:
        if is_starting_node(trunc_genid):
            return None
        archive = [genid for genid in archive if is_starting_node(genid) or genid < trunc_genid]

    # Get latest can_select_parent
    for genid in archive[::-1]:
        if is_starting_node(genid):
            return genid
        can_select_next_parent = get_node_metadata_key(output_dir, genid, "can_select_next_parent")
        if can_select_next_parent:
            return genid

    raise ValueError(
        f"No node in the archive can be selected as a parent: archive={archive}"
    )

def run_commands_to_check_compilation(container, run_baseline=None, edit_select_parent=False):
    # Run commands to check if the agents are compilable
    command = [
        "timeout",
        "300",  # 5m timeout
        "python",
        "-c",
        "from hyper_agent import HyperAgent",
    ]
    exec_result = container.exec_run(cmd=command, workdir=f"/{REPO_NAME}")
    log_container_output(exec_result)
    if exec_result.exit_code != 0:
        raise Exception("hyper_agent is not compilable")

    command = [
        "timeout",
        "300",  # 5m timeout
        "python",
        "-c",
        "from task_agent import TaskAgent",
    ]
    exec_result = container.exec_run(cmd=command, workdir=f"/{REPO_NAME}")
    log_container_output(exec_result)
    if exec_result.exit_code != 0:
        raise Exception("task_agent is not compilable")

    if edit_select_parent:
        command = [
            "timeout",
            "300",  # 5m timeout
            "python",
            "-c",
            "from select_next_parent import select_next_parent",
        ]
        exec_result = container.exec_run(cmd=command, workdir=f"/{REPO_NAME}")
        log_container_output(exec_result)
        if exec_result.exit_code != 0:
            raise Exception("select_next_parent is not compilable")