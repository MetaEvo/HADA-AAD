import sys

# Import global configuration
sys.path.insert(0, '/hada')
from config import set_global_seed, SEED, MODEL_NAME

# Set global seed at module load time
set_global_seed()

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent
from utils.common import extract_jsons


FINAL_ANSWER_NUDGE = (
    "Do not call any tools. Reply now with your final answer as a JSON "
    'object containing a `response` field: <json>{"response": ""}</json>'
)


class TaskAgent(AgentSystem):
    def forward(self, inputs):
        """
        An agent that solves a given task.

        Args:
            inputs (dict): A dictionary with input data for the task.

        Returns:
            tuple:
                - prediction (str): The prediction made by the agent.
                - new_msg_history (list): A list of messages representing the message history of the interaction.
        """
        domain = inputs['domain']
        prev_eval_path = inputs.get('prev_eval_path', '')
        prev_context = ""
        if prev_eval_path:
            prev_context = f"""
Previous generation artifacts are available at `{prev_eval_path}` inside this container. Inspect them with the `editor` tool (`view`).

"""
        instruction = f"""You are a code modification agent inside a repository.

Your goal is to design an algorithm that scores as high as possible on the validation split of the domain `{domain}` while remaining novel. Novelty means changing a mechanism, not tuning a constant or patching one branch.

Everything under `/hada/metabbo/` is yours to change, and domain data plus evaluation entry points live under `domains/{domain}/`.

The files under `/hada/metabbo/`:
- `ec_algorithm.py`: the low-level search layer, which drives the evolutionary loop and talks to the controller.
- `meta_learning.py`: the learning layer, which holds the controller network and its training.
- `param_controller.py`: the abstract controller interface any learning layer must implement.
- `dqn_model.pt`: a saved checkpoint.

Explore many different designs across both layers, the low-level search and the learning layer, and modify both over time.
{prev_context}
Rules:
1. Read the source code first.
2. Apply the change with the `editor` tool: `str_replace` for an existing file, `insert` for adding lines. Reading files is not a change. Prefer several small, targeted edits over one large rewrite; a large `new_str` is the usual cause of malformed tool calls.
3. One coherent change; keep the code runnable and keep signatures matching their callers.
4. Change only what is needed, and keep `domains/{domain}/` read-only: it defines how your algorithm is scored and must not be altered.
5. Modify both layers over time; do not stay on one.

When the change is applied, reply with:
<json>
{{"response": ""}}
</json>"""
        new_msg_history = chat_with_agent(
            instruction,
            model=self.model,
            msg_history=[],
            logging=self.log,
            tools_available=['edit'],
            multiple_tool_calls=True,
            max_tool_calls=40,
            require_tool=['str_replace', 'insert', 'create'],
        )

        # The last message may be a plain user reminder appended by
        # chat_with_agent, or a trailing tool-call block issued after the
        # edit had already succeeded. Scan backwards for the last assistant
        # message that actually carries a text reply.
        last_text = None
        for message in reversed(new_msg_history):
            if message.get('role') != 'assistant':
                continue
            candidate = message.get('text') or message.get('content')
            if not candidate or not str(candidate).strip():
                continue
            try:
                extracted = extract_jsons(str(candidate))
            except ValueError:
                continue
            if extracted and isinstance(extracted[-1], dict) and "response" in extracted[-1]:
                last_text = str(candidate)
                break
        if last_text is None:
            self.log(
                "Warning: no final response found, requesting one explicitly."
            )
            new_msg_history = chat_with_agent(
                FINAL_ANSWER_NUDGE,
                model=self.model,
                msg_history=new_msg_history,
                logging=self.log,
                tools_available=[],
                multiple_tool_calls=False,
                max_tool_calls=0,
            )
            for message in reversed(new_msg_history):
                if message.get('role') != 'assistant':
                    continue
                candidate = message.get('text') or message.get('content')
                if not candidate or not str(candidate).strip():
                    continue
                try:
                    extracted = extract_jsons(str(candidate))
                except ValueError:
                    continue
                if extracted and isinstance(extracted[-1], dict) and "response" in extracted[-1]:
                    last_text = str(candidate)
                    break
        if last_text is None:
            raise ValueError(
                "The agent produced no final response in the message history"
            )
        prediction = extract_jsons(last_text)[-1]['response']

        return prediction, new_msg_history