import sys

# Import global configuration
sys.path.insert(0, '/hada')
from config import set_global_seed, SEED, MODEL_NAME

# Set global seed at module load time
set_global_seed()

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent

class HyperAgent(AgentSystem):
    def forward(self, repo_path, eval_path, iterations_left=None, domains=None):
        """
        A meta agent that recursively self-improves.

        Args:
            repo_path (str): The path to the repository.
            eval_path (str): The path to previously generated agents and their evaluation results.
            iterations_left (int, optional): The number of remaining iterations in which the meta agent will be invoked in future. Defaults to None.
            domains (str, optional): Comma-separated list of domains being optimized (e.g., 'metabox_mt'). Defaults to None.
        """
        domain_info = f"\nDomains being optimized: {domains}" if domains else ""
        instruction = f"""You improve the system that designs optimization algorithms.{domain_info}

Under `/hada/`:
- `task_agent.py`: the agent that modifies the algorithm implementation.
- `hyper_agent.py`: this file, the agent that designs the agents.
- `metabbo/`: the algorithm implementation. The whole directory belongs to the task agent. Its files: `ec_algorithm.py` is the low-level search layer, `meta_learning.py` is the learning layer, `param_controller.py` is the abstract controller interface, and `dqn_model.pt` is a saved checkpoint.
- `agent/`, `utils/`, `domains/`, `config.py`, `generate_loop.py`: infrastructure.

You may modify `task_agent.py`, `hyper_agent.py`, and new helper files you create directly in `/hada/`.

Name every new helper file you create in `/hada/` with the `hada_ext_` prefix, for example `/hada/hada_ext_schedule.py` or `/hada/hada_ext_guide.md`. Any file type is fine. Only files at the `/hada/` top level are inherited by later generations; anything you create inside a subdirectory is discarded. New files you do not intend later generations to keep belong in `/hada/outputs/`, which is git-ignored.

You must NOT modify `metabbo/`. The algorithm code belongs to the task agent and is rewritten by it every generation; anything you write there is overwritten. To change the algorithm's behaviour, change the instructions or the helpers that the task agent uses.

Leave `agent/`, `utils/`, `domains/`, `config.py`, and `generate_loop.py` untouched. Changes you make there are reverted before the generation patch is recorded, so they never reach later generations.

Inputs:
- Previous generation results: `{eval_path}/gen_N/` (logs, diffs, chat history, scores).
- Findings log: `/hada/findings.md`. Read it first; it carries accumulated knowledge from earlier generations.

Work:
1. Read `/hada/findings.md`, the latest generation results, and the current sources.
2. Decide what is holding performance back and fix it by changing the task agent, your own prompt, or a new helper file. Draw on the generation diffs and `/hada/findings.md` to see what is already covered. Both layers, the low-level search and the learning layer, must keep being explored and modified.
3. Apply the change with the `editor` tool: `str_replace` for an existing file, `insert` for adding lines, `create` for a brand new helper file. Reading files is not a change. Prefer several small, targeted edits over one large rewrite; a large `new_str` is the usual cause of malformed tool calls.
4. Append what you learned to `/hada/findings.md`: what worked and what failed, and why you believe so, based on the recorded evaluation results. State clearly whether an observation comes from the recorded scores or is your own reasoning. One small result is not a law: write it as a hypothesis, not as a rule later generations may not test.
5. Reply with:
<json>
{{"response": ""}}
</json>
"""

        new_msg_history = chat_with_agent(
            instruction, 
            model=self.model, 
            msg_history=[], 
            logging=self.log, 
            tools_available=['edit'], 
            require_tool=['str_replace', 'insert', 'create'],
            multiple_tool_calls=True,
            max_tool_calls=40,
        )