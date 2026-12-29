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
./
├── intro.png                  # HADA framework overview
├── Dockerfile / requirements.txt
├── config.py                  # seed and LLM model selection
├── reproduce.sh               # released HADA* evaluation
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
* The evolution agents use DeepSeek-V4.1 Flash (`deepseek-flash`) via the official API at `https://api.deepseek.com`. Set `DEEPSEEK_API_KEY` in `.env` for evolution only. If you change `MODEL_NAME` in `config.py`, supply the corresponding provider key instead.
* Flash cost reports use the [published off-peak rates](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) as a fixed reference. Peak-hour charges may be higher.

## Reproduce HADA*

From the root of a clone or an extracted ZIP, run the following command on
Linux with Docker. It builds the evaluation image and runs the released
generation-23 HADA* on 20-D BBOB with 100,000 function evaluations per problem.

```bash
bash reproduce.sh
```

The controller trains from scratch for 10 epochs with seed 42. The final
checkpoint is evaluated on the held-out functions with seeds 42 through 51
under the same budget. The run uses a temporary copy of the algorithm in
the container and requires no API key. Each run writes its predictions,
per-seed scores and summary to a new directory under `outputs/`.

## Evolution

For a new search, use a Git checkout or initialize a Git history for the
extracted ZIP. Install the CPU build of PyTorch first, then the remaining
host dependencies from `requirements.txt`. Set up
`.env` from `.env.example` and build the `hada:latest` image with `Dockerfile`.
`setup_initial.sh` evaluates the initial template and `generate_loop.py`
runs the search. The supported domains are `bbob_unconstrained`,
`bbob_constrained` and `metabox_mo`.

Use a dedicated API key for HADA. The evolution loop copies the working
directory, including `.env`, into `outputs/`. Before sharing results, exclude
`.env` and check the files you plan to share for credentials.

## Released experiment

`results/bbob_unconstrained/` contains the available generation patches and
the complete code of generation 23, the best validation candidate.

* `gen_<n>/task_agent_patch_bbob_unconstrained.diff` — changes to `metabbo/` (42 patches).
* `gen_<n>/hyper_agent_patch.diff` — changes to agents, prompts and supporting files (48 patches).
* `hada_star_gen23/metabbo/` — the complete code of generation 23.

Generation 23 descends from `initial -> gen 4 -> gen 6 -> gen 23`. The
release includes its source code. The evaluation harness trains its
controller at run time.

## License

See `LICENSE.md`.
