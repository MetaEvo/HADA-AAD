import os
import sys
import json

# Add the project root to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Import global configuration
sys.path.insert(0, '/hada')
from config import set_global_seed, SEED, MODEL_NAME

# Set global seed at module load time
set_global_seed()

import argparse
import importlib
import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pandas as pd
from types import ModuleType, SimpleNamespace

from domains.evaluation import (
    bbob_budget, check_evaluation, evaluate_run, evaluation_seeds,
    mean_prediction, split_suffix, training_epochs,
)


def get_dataset(domain, subset=""):
    if domain not in ("bbob_unconstrained", "bbob_constrained", "metabox_mo"):
        raise ValueError(f"No dataset available for unknown domain '{domain}'")
    return pd.read_csv(f"./domains/{domain}/dataset{subset}.csv", dtype=str)

def run_agent(TaskAgent, model, row, evals_folder, format_input_dict, question_id_col, run_task_agent=True, generate_log_path=None, prev_eval_path=""):
    question_id = row[question_id_col]
    chat_history_path = os.path.join(evals_folder, f"chat_history_{question_id}.md")
    agent = TaskAgent(model=model, chat_history_file=chat_history_path)
    
    # Configure log output when a generate_log_path is provided
    if generate_log_path:
        import logging
        log_handler = logging.FileHandler(generate_log_path)
        log_handler.setLevel(logging.INFO)
        log_formatter = logging.Formatter("%(asctime)s - %(message)s")
        log_handler.setFormatter(log_formatter)
        thread_logger = logging.getLogger(f"run_agent_{question_id}")
        thread_logger.setLevel(logging.INFO)
        thread_logger.addHandler(log_handler)
        
        def log_with_file(msg):
            msg_str = str(msg)
            thread_logger.info(msg_str)
            print(msg_str, flush=True)
        
        agent.log = log_with_file
    
    inputs = format_input_dict(row)
    if prev_eval_path:
        inputs['prev_eval_path'] = prev_eval_path

    # Other domains call the task agent directly
    prediction, _ = agent.forward(inputs)
    return prediction


def load_task_agent(agent_path: str):
    """
    agent_path can be:
      - a python file path: ./task_agent.py or /abs/path/task_agent.py
      - a module path: proofgrader.task_agent or my_pkg.my_agent
    Returns: TaskAgent class
    """
    # Case 1: looks like a file path or exists on disk
    if agent_path.endswith(".py") or os.path.exists(agent_path):
        abs_path = os.path.abspath(agent_path)
        spec = importlib.util.spec_from_file_location("agent_module", abs_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec from file: {abs_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "TaskAgent"):
            raise AttributeError(f"No TaskAgent found in file: {abs_path}")
        return mod.TaskAgent

    # Case 2: interpret as module path
    mod = importlib.import_module(agent_path)
    if not hasattr(mod, "TaskAgent"):
        raise AttributeError(f"No TaskAgent found in module: {agent_path}")
    return mod.TaskAgent

def harness(
    agent_path="./task_agent.py",
    output_dir="./outputs",
    run_id=None,
    domain="bbob_unconstrained",
    num_samples=-1,
    save_interval=100,
    num_workers=5,
    resume_from=None,
    subset="",
    split="validate",
    eval_splits=None,
    eval_seeds=None,
    eval_seeds_by_split=None,
    prev_eval_path="",
    skip_task_agent=False,
    num_epochs=None,
    bins=5,
    bbob_fes=None,
):
    # Import the domain adapter (format_input_dict / QUESTION_ID / MODEL)
    utils_module_path = f"domains.{domain}.utils"
    utils_module = importlib.import_module(utils_module_path)
    format_input_dict = utils_module.format_input_dict
    question_id_col = utils_module.QUESTION_ID
    model = utils_module.MODEL

    eval_splits = eval_splits or [split]
    if any(name not in ('train', 'validate', 'test') for name in eval_splits):
        raise ValueError(f"Unknown evaluation split in {eval_splits}")
    if bbob_fes is not None and domain != 'bbob_unconstrained':
        raise ValueError("bbob_fes applies only to unconstrained BBOB")
    final = 'test' in eval_splits
    num_epochs = training_epochs(eval_splits, num_epochs)
    skip_task_agent = skip_task_agent or final
    if not skip_task_agent:
        TaskAgent = load_task_agent(agent_path)

    def evaluation_inputs(row):
        inputs = format_input_dict(row)
        if domain == 'bbob_unconstrained':
            inputs['max_evals'] = bbob_budget(inputs['dimension'], override=bbob_fes)
        return inputs

    # Specify output folder
    if resume_from:
        output_folder = os.path.abspath(resume_from)
    else:
        run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S_%f") if run_id is None else run_id
        )
        output_folder = os.path.join(os.getcwd(), output_dir, run_id)

    # Create output folder
    evals_folder = os.path.join(output_folder, "agent_evals")
    os.makedirs(evals_folder, exist_ok=True)
    output_path = os.path.join(output_folder, "predictions.csv")
    
    # Path of generate.log (records task agent and evaluation logs)
    generate_log_path = os.path.join(output_folder, "generate.log")

    # Load existing predictions if available
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path, dtype=str)
        completed_ids = set(
            existing_df[~existing_df["prediction"].isna()][question_id_col]
        )
    else:
        existing_df = None
        completed_ids = set()

    # Get dataset
    dataset = get_dataset(domain=domain, subset=subset)

    # First let the task agent modify the code once, then train the DQN, then
    # evaluate.  When replaying an already-recorded generation
    # (skip_task_agent=True) the code changes are already present, so the task
    # agent must not run again.
    if True:
        if skip_task_agent:
            def log_to_generate(msg):
                print(str(msg), flush=True)

            agent = SimpleNamespace(log=log_to_generate)
        else:
            chat_history_path = os.path.join(evals_folder, "chat_history_task_agent.md")

            # Route log output to generate.log
            import logging

            # File handler for generate.log
            log_handler = logging.FileHandler(generate_log_path)
            log_handler.setLevel(logging.INFO)
            log_formatter = logging.Formatter("%(asctime)s - %(message)s")
            log_handler.setFormatter(log_formatter)

            # Dedicated logger for this domain
            generate_logger = logging.getLogger(f"generate_{domain}")
            generate_logger.setLevel(logging.INFO)
            generate_logger.addHandler(log_handler)

            # Log callback that writes to generate.log and prints to the console
            def log_to_generate(msg):
                msg_str = str(msg)
                generate_logger.info(msg_str)
                print(msg_str, flush=True)

            agent = TaskAgent(model=model, chat_history_file=chat_history_path)
            # Override agent.log so its output also goes to generate.log
            agent.log = log_to_generate

            # Call the task agent with the input of the first problem
            sample_row = dataset.iloc[0].to_dict()
            sample_inputs = format_input_dict(sample_row)
            if prev_eval_path:
                sample_inputs['prev_eval_path'] = prev_eval_path

            agent.log(f"Calling task agent forward() to modify code for {domain} domain...")
            agent.log(f"Model: {model}")

            # Call TaskAgent.forward() directly so HyperAgent's edits to task_agent.py take effect
            prediction, new_msg_history = agent.forward(sample_inputs)

            agent.log(f"Task agent forward completed, {len(new_msg_history)} messages")
            agent.log(f"Task agent completed. Prediction: {prediction}")

            # Save the chat history
            with open(chat_history_path, 'w') as f:
                json.dump(new_msg_history, f, indent=2)

            # Generate task_agent_patch.diff, restricted to metabbo/ so that it
            # holds only the algorithmic increment. Tracked modifications and
            # brand-new untracked files both need to be captured.
            import subprocess
            tracked = subprocess.run(
                ['git', 'diff', '--no-color', '--', 'metabbo'],
                capture_output=True,
                text=True,
                cwd='/hada'
            )
            if tracked.returncode != 0:
                raise RuntimeError(f"git diff failed in /hada: {tracked.stderr}")
            untracked = subprocess.run(
                ['git', 'ls-files', '--others', '--exclude-standard', '--', 'metabbo'],
                capture_output=True,
                text=True,
                cwd='/hada'
            )
            if untracked.returncode != 0:
                raise RuntimeError(
                    f"git ls-files failed in /hada: {untracked.stderr}"
                )
            pieces = [tracked.stdout] if tracked.stdout else []
            for rel_path in untracked.stdout.splitlines():
                rel_path = rel_path.strip()
                if not rel_path:
                    continue
                new_file = subprocess.run(
                    [
                        'git', 'diff', '--no-color', '--no-index',
                        '--', '/dev/null', rel_path,
                    ],
                    capture_output=True,
                    text=True,
                    cwd='/hada'
                )
                if new_file.stdout:
                    pieces.append(new_file.stdout)
            task_agent_patch = ''.join(pieces)
            patch_path = os.path.join(evals_folder, "task_agent_patch.diff")
            with open(patch_path, 'w') as f:
                f.write(task_agent_patch)
            if task_agent_patch:
                agent.log(f"Saved task agent patch to {patch_path}")
            else:
                agent.log(
                    "No changes under metabbo/ detected, saved empty patch"
                )

        # Separate training and validation sets
        log_to_generate(f"Dataset columns: {dataset.columns.tolist()}")
        log_to_generate(f"Dataset shape: {dataset.shape}")
        if 'split' not in dataset.columns:
            raise ValueError(
                f"dataset.csv for domain '{domain}' has no 'split' column; "
                "expected values 'train' and 'validate'"
            )
        log_to_generate(f"Split values: {dataset['split'].unique()}")
        train_dataset = dataset[dataset['split'] == 'train'].copy()
        val_dataset = dataset[dataset['split'] == 'validate'].copy()
        log_to_generate(f"Train dataset size: {len(train_dataset)}, Validate dataset size: {len(val_dataset)}")
        if train_dataset.empty:
            raise ValueError(f"dataset.csv for domain '{domain}' contains no 'train' rows")

        # Import the correct dqn_de_util for this domain
        if domain == "bbob_unconstrained":
            from domains.bbob_unconstrained.dqn_de_util import run_de_and_score
        elif domain == "bbob_constrained":
            from domains.bbob_constrained.dqn_de_util import run_de_and_score
        else:
            from domains.metabox_mo.dqn_de_util import run_de_and_score
        
        # Fit once on the entire training split, even for a partial evaluation.
        agent.log(f"\n=== Training DQN on {len(train_dataset)} training functions (seed=42) ===")
        
        # Locate the gen_N directory
        gen_dir = output_folder
        while gen_dir and not os.path.basename(gen_dir).startswith('gen_'):
            parent = os.path.dirname(gen_dir)
            if parent == gen_dir:
                break
            gen_dir = parent
        if not os.path.basename(gen_dir).startswith('gen_'):
            gen_dir = output_folder
        
        # Import the meta_learning module
        this_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'metabbo')
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        spec2 = importlib.util.spec_from_file_location('meta_mod', os.path.join(this_dir, 'meta_learning.py'))
        meta_mod = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(meta_mod)
        
        # Seed and create the controller
        set_global_seed(SEED)
        import numpy as np
        np.random.seed(SEED)
        
        model_path = os.path.join(this_dir, 'dqn_model.pt')

        # Training happens exactly once per generation. Every requested split
        # then shares this single model during evaluation.
        # Remove any stale model file so every generation trains from scratch
        if os.path.exists(model_path):
            os.remove(model_path)
            agent.log(f"Removed old model file: {model_path}")

        shared_controller = meta_mod.DiscreteDQNController(model_path=model_path, training=True, seed=SEED, bins=bins)

        # Training data collected for plotting
        sweep_returns = []
        step_losses = []  # losses recorded per DQN update step

        for epoch in range(num_epochs):
            agent.log(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
            n_problems = 0

            # Reset controller's cumulative loss/reward for this epoch
            shared_controller.reset_loss()

            for _, row in train_dataset.iterrows():
                try:
                    inputs = evaluation_inputs(row)
                    # Training mode: run_de_and_score updates the DQN model
                    result = run_de_and_score(inputs, log_fn=agent.log, mode='train', controller=shared_controller, seed=SEED)

                    # Collect training data
                    if not isinstance(result, dict):
                        raise ValueError("Missing training result")
                    n_problems += 1
                    if result.get('controller') is not None:
                        shared_controller = result['controller']
                except Exception as exc:
                    raise RuntimeError(
                        f"Training failed at epoch {epoch + 1}, problem {row[question_id_col]}"
                    ) from exc

            # Save model after each epoch
            if model_path:
                shared_controller.save(model_path)

            # Get DQN return and loss from controller (entire epoch's cumulative reward)
            sweep_return = shared_controller.get_sweep_return()
            sweep_returns.append(sweep_return)
            # Read the accumulated loss history from the controller (per DQN update step)
            step_losses = shared_controller.get_loss_history()

            agent.log(f"[{domain}] Epoch {epoch + 1} total return: {sweep_return:.4f} (from {n_problems} problems)")

        # After training for this generation: log the arrays and plot the curves
        agent.log(f"\n[{domain}] DQN Training Loss Array (per update step): {step_losses}")
        agent.log(f"[{domain}] DQN Epoch Return Array: {sweep_returns}")

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        if step_losses:
            downsampled_losses = step_losses[::5]
            losses_to_plot = downsampled_losses
        else:
            losses_to_plot = []

        # Figure 1: Return curve (raw data)
        fig1, ax1 = plt.subplots(figsize=(7, 5))
        ax1.plot(range(1, len(sweep_returns) + 1), sweep_returns, 'b-o', linewidth=2.5, markersize=8, alpha=0.8)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Epoch Return', fontsize=12)
        ax1.set_title(f'{domain} - Epoch Return', fontsize=14)
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path1 = os.path.join(gen_dir, f'{domain}_return_curves.png')
        plt.savefig(plot_path1, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[{domain}] Return curve saved to {plot_path1}")

        # Figure 2: Loss curve
        if losses_to_plot:
            fig2, ax2 = plt.subplots(figsize=(7, 5))
            use_log_scale = False
            if max(losses_to_plot) > 100 * min([x for x in losses_to_plot if x > 0] + [1.0]):
                losses_to_plot = [np.log1p(x) for x in losses_to_plot]
                use_log_scale = True

            ax2.plot(range(1, len(losses_to_plot) + 1), losses_to_plot, 'r-', linewidth=1.5, alpha=0.7)
            ax2.set_xlabel('Update Interval (every 10 steps)', fontsize=12)
            ax2.set_ylabel('Training Loss (log scale)' if use_log_scale else 'Training Loss', fontsize=12)
            ax2.set_title(f'{domain} - DQN Training Loss per 10 Updates', fontsize=14)
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            plot_path2 = os.path.join(gen_dir, f'{domain}_loss_curves.png')
            plt.savefig(plot_path2, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[{domain}] Loss curve saved to {plot_path2}")
        
        # Step 2: evaluate every requested split against the single trained model.
        for split in eval_splits:
            # Select the evaluation split: evolution only uses train/validate;
            # test is reserved for the standalone final evaluation (run_eval.py)
            if split == 'test':
                eval_dataset = pd.read_csv(f"./domains/{domain}/test_dataset.csv", dtype=str)
            elif split == 'train':
                eval_dataset = train_dataset
            elif split == 'validate':
                eval_dataset = val_dataset
            else:
                raise ValueError(f"Unsupported split '{split}' for domain '{domain}'")
            if num_samples > 0:
                eval_dataset = eval_dataset.iloc[:num_samples]
            if eval_dataset.empty:
                raise ValueError(f"No problems for split '{split}' in domain '{domain}'")
            agent.log(f"Evaluating on split '{split}' with {len(eval_dataset)} problems")

            split_output_folder = output_folder + split_suffix(split)
            split_output_path = os.path.join(split_output_folder, "predictions.csv")
            os.makedirs(split_output_folder, exist_ok=True)

            seeds = evaluation_seeds(split, eval_seeds, eval_seeds_by_split)
            agent.log(f"\n=== Evaluating on {len(eval_dataset)} {split} functions with seeds {seeds} ===")
        
            # Load the trained model (a single shared model)
            test_controller_base = meta_mod.DiscreteDQNController(model_path=model_path, training=False, seed=SEED, bins=bins)
            if final and hasattr(shared_controller, 'net'):
                # Use the exact final online weights even for tolerant checkpoint loaders.
                test_controller_base.net.load_state_dict(shared_controller.net.state_dict(), strict=True)
            
            # Collect results for all seeds
            all_seed_predictions = []  # prediction list per seed
            all_seed_scores = []  # mean score per seed
            failed_runs = []
            
            for seed in seeds:
                agent.log(f"\n--- Testing with seed {seed} ---")
                
                # Seed the run (affects DE random initialization while reusing the same DQN model)
                set_global_seed(seed)
                np.random.seed(seed)
                
                seed_predictions = [None] * len(eval_dataset)
                seed_scores = []
                
                for i, (_, row) in enumerate(eval_dataset.iterrows()):
                    values = evaluate_run(
                        run_de_and_score, evaluation_inputs(row), log_fn=agent.log,
                        controller=test_controller_base, seed=seed, failed_runs=failed_runs,
                    )
                    seed_predictions[i] = values
                    seed_scores.append(values[0])
                
                seed_mean = np.mean(seed_scores)
                seed_std = np.std(seed_scores)
                all_seed_predictions.append(seed_predictions)
                all_seed_scores.append(seed_mean)
                
                agent.log(f"[Seed {seed}] Mean Score: {seed_mean:.4f} +/- {seed_std:.4f}")
        
            check_evaluation(split, failed_runs, len(seeds) * len(eval_dataset))
            # Compute the mean and standard deviation over the evaluated seeds
            overall_mean = np.mean(all_seed_scores)
            overall_std = np.std(all_seed_scores)
            
            agent.log(f"\n{'='*60}")
            agent.log(f"Overall Results ({len(seeds)} seeds)")
            agent.log(f"{'='*60}")
            agent.log(f"Mean Score: {overall_mean:.4f} +/- {overall_std:.4f}")
            agent.log(f"Per-seed means: {[f'{s:.4f}' for s in all_seed_scores]}")
            
            # Compute the mean and standard deviation per problem
            per_problem_predictions = []
            for idx, rows in enumerate(zip(*all_seed_predictions, strict=True)):
                per_problem_predictions.append(mean_prediction(rows))
                scores = [row[0] for row in rows]
                agent.log(f"  Problem {idx}: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

            # Save predictions.csv (using the evaluated seeds' average score)
            dataset = eval_dataset.copy().reset_index(drop=True)
            if 'split' in dataset.columns:
                dataset['split'] = split
            dataset["prediction"] = per_problem_predictions
            dataset.to_csv(split_output_path, index=False)
            agent.log(f"Final predictions ({len(seeds)}-seed average) saved to {split_output_path}")
            
            # Save the detailed multi-seed report
            multi_seed_report = {
                'overall_mean_score': float(overall_mean),
                'overall_std_score': float(overall_std),
                'per_seed_means': [float(s) for s in all_seed_scores],
                'seeds': seeds,
                'train_seed': SEED,
                'num_epochs': num_epochs,
                'scores_by_seed': [[row[0] for row in rows] for rows in all_seed_predictions],
                'failed_runs': failed_runs,
            }
            if domain == 'bbob_unconstrained':
                multi_seed_report['fes_per_problem'] = [
                    bbob_budget(int(dim), override=bbob_fes) for dim in eval_dataset['dimension']
                ]
            
            report_path = os.path.join(split_output_folder, 'multi_seed_report.json')
            with open(report_path, 'w') as f:
                json.dump(multi_seed_report, f, indent=2)
            agent.log(f"Multi-seed report saved to {report_path}")
        
        # Every split shares the same trained model, so it is only removed once
        # all evaluation passes are done. The next generation retrains from
        # scratch against a fresh commit anyway.
        if os.path.exists(model_path):
            os.remove(model_path)
            agent.log(f"Cleaned up model cache: {model_path}")
        
        return output_folder
    else:
        # Add a prediction column
        if existing_df is not None:
            dataset = dataset.merge(
                existing_df[[question_id_col, "prediction"]], on=question_id_col, how="left"
            )
        else:
            dataset["prediction"] = None
        predictions = dataset["prediction"].tolist()
    futures = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for i, row in dataset.iterrows():
            if (
                pd.notna(row["prediction"]) or row[question_id_col] in completed_ids
            ):  # pyright: ignore
                continue
            futures.append(
                (
                    i,
                    executor.submit(
                        run_agent,
                        TaskAgent, model, row, evals_folder,
                        format_input_dict, question_id_col,
                        generate_log_path=generate_log_path,
                        prev_eval_path=prev_eval_path,
                    ),
                )
            )

        for idx, future in futures:
            prediction = future.result()
            predictions[idx] = prediction

            if (idx + 1) % save_interval == 0:
                dataset["prediction"] = predictions
                dataset.to_csv(output_path, index=False)
                print(f"Checkpoint saved to {output_path}")

    # Final save
    dataset["prediction"] = predictions
    dataset.to_csv(output_path, index=False)
    print(f"Final predictions saved to {output_path}")

    return output_folder


def parse_seeds(text):
    """Parse '42-51' or '42,43,44' into a list of ints."""
    text = text.strip()
    if not text:
        return []
    if "-" in text and "," not in text:
        start, end = text.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(s.strip()) for s in text.split(",") if s.strip()]


def main():
    """Main entry point for harness."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Evaluate a system on the search arena dataset."
    )
    parser.add_argument(
        "--agent_path", type=str, default="./task_agent.py", help="Path to the agent"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs", help="Output directory"
    )
    parser.add_argument("--run_id", type=str, default=None, help="Run ID")
    parser.add_argument(
        "--domain",
        type=str,
        choices=["bbob_unconstrained", "bbob_constrained", "metabox_mo"],
        required=True,
        help="Domain to evaluate",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of samples to evaluate, -1 for all",
    )
    parser.add_argument(
        "--save_interval", type=int, default=100, help="Save to CSV every n samples"
    )
    parser.add_argument(
        "--num_workers", type=int, default=5, help="Number of parallel workers"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to an existing output folder to resume from",
    )
    parser.add_argument(
        "--subset", type=str, default="", help="Subset of the dataset to evaluate"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validate",
        choices=["train", "validate", "test"],
        help="Split to evaluate on ('test' reads test_dataset.csv; used only for final evaluation)",
    )
    parser.add_argument(
        "--eval_splits",
        type=str,
        default="",
        help="Comma-separated splits to evaluate in one process, e.g. 'train,validate'. Overrides --split for bbob domains",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Evaluation seeds for non-train splits (validate: 42-46, test: 42-51)",
    )
    parser.add_argument(
        "--seeds_by_split",
        type=str,
        default="",
        help="Per-split seed lists separated by ';', e.g. 'validate=42-46;test=42-51'; overrides --seeds",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Training epochs (10 with a test split, 5 for proxy evaluation)",
    )
    parser.add_argument(
        "--bbob_fes",
        type=int,
        default=None,
        help="Override the unconstrained BBOB budget per problem for training and evaluation",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=5,
        help="Number of discrete values per controlled parameter (5 gives the 25 actions of the paper)",
    )
    parser.add_argument(
        "--prev_eval_path", type=str, default="", help="Path to the previous generation's eval artifacts inside the container"
    )
    parser.add_argument(
        "--skip_task_agent",
        action="store_true",
        help="Skip the task agent code edit step (used when replaying an already-recorded generation)",
    )
    args = parser.parse_args()
    # Clear sys.argv so third-party libraries such as metaevobox do not parse these args on init
    sys.argv = [sys.argv[0]]
    eval_splits = (
        [s.strip() for s in args.eval_splits.split(",") if s.strip()]
        if args.eval_splits
        else None
    )
    eval_seeds = parse_seeds(args.seeds) if args.seeds else None
    eval_seeds_by_split = {}
    if args.seeds_by_split:
        for item in args.seeds_by_split.split(";"):
            item = item.strip()
            if not item:
                continue
            name, _, seed_text = item.partition("=")
            eval_seeds_by_split[name.strip()] = parse_seeds(seed_text.strip())
    harness(
        agent_path=args.agent_path,
        output_dir=args.output_dir,
        run_id=args.run_id,
        domain=args.domain,
        num_samples=args.num_samples,
        save_interval=args.save_interval,
        num_workers=args.num_workers,
        resume_from=args.resume_from,
        subset=args.subset,
        split=args.split,
        eval_splits=eval_splits,
        eval_seeds=eval_seeds,
        eval_seeds_by_split=eval_seeds_by_split,
        prev_eval_path=args.prev_eval_path,
        skip_task_agent=args.skip_task_agent,
        num_epochs=args.num_epochs,
        bins=args.bins,
        bbob_fes=args.bbob_fes,
    )


if __name__ == "__main__":
    main()
