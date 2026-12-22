# Hyper Algorithm Design Agent (HADA)

HADA automates the design of Meta-Black-Box Optimization (MetaBBO) algorithms
by evolving a MetaBBO codebase with two LLM coding agents: a *hyper agent*
rewrites how the design is carried out (including the task agent and itself),
while a *task agent* rewrites the algorithm inside `metabbo/`. Candidates are
trained and evaluated in isolated containers, and the scored ones form an
algorithm evolution tree used to sample the next parent.

This release contains the framework with three optimization domains
(single-objective BBOB, constrained BBOB and multi-objective WFG) and the
BBOB-unconstrained experiment reported in the paper.

![HADA framework](intro.png)

## Repository layout

```
HADA-AAD/
├── intro.png                  # HADA framework overview
├── Dockerfile / requirements.txt
├── config.py                  # seed and LLM model selection
├── setup_initial.sh           # initial-generation evaluation
├── generate_loop.py           # main evolution loop
├── hyper_agent.py / task_agent.py / run_hyper_agent.py
├── run_test_eval.py / eval_gen_algorithm.py
├── select_next_parent.py / findings.md
├── agent/                     # LLM client, tool-use loop, editor tool, token accounting
├── utils/                     # container, git, archive and evaluation helpers
├── domains/                   # three domains + harness and reporting
├── analysis/                  # progress curves and the evolution tree
├── metabbo/                   # initial MetaBBO template (DE + discrete-DQN controller)
└── results/bbob_unconstrained/ # released generation patches and the gen-23 algorithm
```

## Requirements

* Linux with Docker, Git and GNU patch.
* Python 3.12 (the image is built from `python:3.12-slim`).
* The default backbone is DeepSeek-V4.1 Flash (`deepseek-flash`) via the official API at `https://api.deepseek.com`. Set `DEEPSEEK_API_KEY` in `.env`. If you change `MODEL_NAME` in `config.py`, supply the corresponding provider key instead.
* Flash cost reports use the [published off-peak rates](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) as a fixed reference. Peak-hour charges may be higher.

## Setup

Clone the repository and enter the project directory.

```bash
git clone https://github.com/MetaEvo/HADA-AAD.git
cd HADA-AAD
```

If you downloaded the ZIP archive, run the following commands in the
extracted directory to create the initial commit used by HADA. Skip this
step if you cloned the repository.

```bash
git init
git add .
git commit -m "Initial commit"
```

From the project root, configure the environment and build the evaluation image.

```bash
cp .env.example .env            # set your provider key in .env
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
docker build -t hada -f Dockerfile .
```

Use a dedicated API key for HADA. The evolution loop copies the working
directory, including `.env`, into `outputs/`. Before sharing results, exclude
`.env` and check the files you plan to share for credentials.

## Running

```bash
bash setup_initial.sh bbob_unconstrained
python generate_loop.py --domains bbob_unconstrained --max_generation 50 \
    --parent_selection score_child_prop
```

`--domains` also accepts `bbob_constrained` and `metabox_mo`.

## Released experiment

`results/bbob_unconstrained/` contains the available generation patches and
the complete code of generation 23, the best validation candidate.

* `gen_<n>/task_agent_patch_bbob_unconstrained.diff` — changes to `metabbo/` (42 patches).
* `gen_<n>/hyper_agent_patch.diff` — changes to agents, prompts and supporting files (48 patches).
* `hada_star_gen23/metabbo/` — the complete code of generation 23.

Generation 23 descends from `initial -> gen 4 -> gen 6 -> gen 23`. Copy its
code over the template to use it directly:

```bash
cp results/bbob_unconstrained/hada_star_gen23/metabbo/*.py metabbo/
```

Alternatively, start from the original template and use `git apply` to apply
the task agent patches for generations 4, 6 and 23 in that order.

Run the following command to score the released algorithm on the held-out test split.

```bash
docker run --rm --network=host -v "$PWD":/hada -w /hada hada:latest bash -lc \
  "python -m domains.harness --domain bbob_unconstrained --split test \
   --skip_task_agent --seeds 42-51 --num_epochs 10"
```

The controller is trained by the harness at evaluation time; no fixed
checkpoint is shipped.

## License

See `LICENSE.md`.
