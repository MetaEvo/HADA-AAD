import re
import json
import inspect
import sys

# Try to import global config, fallback to local imports if not available
try:
    sys.path.insert(0, '/hada')
    from config import MODEL_NAME, set_global_seed
    # Set global seed
    set_global_seed()
    DEFAULT_MODEL = MODEL_NAME
except ImportError:
    from agent.llm import QWEN_MODEL
    DEFAULT_MODEL = QWEN_MODEL

from agent.llm import get_response_from_llm, QWEN_MODEL, OPENAI_MINI_MODEL, DOUBAO_MODEL
from agent.tools import load_tools

def get_tooluse_prompt(tool_infos=[]):
    """
    Get the prompt for using the available tools.
    """
    # If no tools are available, return an empty string
    if not tool_infos or len(tool_infos) == 0:
        return ""
    # Create the prompt
    tools_available = [str(tool_info) for tool_info in tool_infos]
    tools_available = '\n\n'.join(tools_available) if tools_available else 'None'
    tooluse_prompt = """Here are the available tools:
```
{tools_available}
```

You can use tools in this format:
<json>
{{
    "tool_name": ...,
    "tool_input": ...
}}
</json>

You can use MULTIPLE tools in a single response by including multiple JSON blocks.
STRICTLY FOLLOW THE FORMAT OF TOOL_NAME AND TOOL_INPUT ABOVE.
DO NOT HALLUCINATE OR MAKE UP ANYTHING.

Every response must contain at least one tool call in the format above. A reply that only describes what you intend to do is discarded and wastes a turn, so never answer with plans, acknowledgements or progress statements on their own.
""".format(tools_available=tools_available)
    return tooluse_prompt.strip()

def should_retry_tool_use(response, tool_uses=None, finish_reason=None):
    """
    Check if the response attempts to use a tool,
    but ran out of output context.
    """
    # The provider reports a truncated completion explicitly
    if finish_reason == "length":
        return True

    # If there are tool uses, we don't need to check for retry
    if tool_uses is not None and len(tool_uses) > 0:
        return False

    # Find positions of the markers
    json_pos = response.find("<json>")
    tool_name_pos = response.find("tool_name")
    tool_input_pos = response.find("tool_input")

    # Check ordering and length condition
    if (
        json_pos != -1
        and tool_name_pos != -1
        and tool_input_pos != -1
        and json_pos < tool_name_pos < tool_input_pos
        and len(response) >= 2000
    ):
        return True

    # No retry
    return False

def check_for_tool_uses(response):
    """
    Checks if the response contains one or more tool calls in json code blocks.
    Returns a list of tool use dictionaries.
    """
    pattern = r'<json>\s*(\{.*?\})\s*</json>'
    matches = re.findall(pattern, response, re.DOTALL)
    tool_uses = []

    for match in matches:
        try:
            tool_use = json.loads(match)
        except json.JSONDecodeError as e:
            # A truncated or badly escaped block is a real failure: dropping it
            # silently makes the agent repeat the same unusable call forever.
            tool_uses.append({
                'tool_name': None,
                'tool_input': None,
                'parse_error': f"{match[:200]!r} is not valid JSON ({e})",
            })
            continue
        # Blocks without tool_name/tool_input are final answers, not tool calls
        if 'tool_name' not in tool_use or 'tool_input' not in tool_use:
            continue
        tool_uses.append(tool_use)

    # Some providers emit their native markup instead of the requested
    # `<json>` format. Reject it explicitly so the model is told to convert,
    # rather than adding a parser per provider.
    if not tool_uses:
        native = _detect_native_markup(response)
        if native is not None:
            return [{
                'tool_name': None,
                'tool_input': None,
                'parse_error': (
                    f"the reply used the provider-native `{native}` markup, "
                    f"which is not a tool call here"
                ),
            }]

    return tool_uses if tool_uses else None


def _detect_native_markup(response):
    """Name of the provider-native markup the reply used, if any.

    Detecting it only lets us reject the reply with an actionable error; the
    call is never executed, so no per-provider parsing has to be maintained.
    """
    bar = r'[|｜]'
    match = re.search(
        r'<\s*' + bar + r'+\s*([A-Za-z]+)\s*' + bar + r'+\s*(?:calls|invoke)\b',
        response,
    )
    if match is None:
        return None
    return match.group(1)


def is_edit_call(tool_name, tool_input):
    """True when the call itself is an edit request, not just a read."""
    if tool_name == 'editor' and isinstance(tool_input, dict):
        return tool_input.get('command') in ('str_replace', 'insert', 'create')
    return False

def edit_succeeded(tool_name, tool_input, tool_output):
    """True only when the edit request actually reached and changed a file.

    ``editor`` reports failures as an ``Error: ...`` string rather than
    raising, so a call that was made but failed must not count as a change.
    """
    if not is_edit_call(tool_name, tool_input):
        return False
    if not isinstance(tool_output, str):
        return True
    return not tool_output.lstrip().startswith("Error")

def process_tool_call(tools_dict, tool_name, tool_input, parse_error=None):
    if parse_error is not None:
        # Feeding the parse error back is the only way the model can fix the
        # escaping or the truncation; the call itself never reached a tool.
        return (
            f"Error: your tool call was not executed because {parse_error}."
            f" Only `<json>{{\"tool_name\": ..., \"tool_input\": ...}}"
            f"</json>` blocks are executed; any other tool syntax is "
            f"ignored. Rewrite the call in that format with valid JSON "
            f"escaping. If the content is long, split it into several "
            f"smaller edits instead of one giant call."
        )
    try:
        if tool_name not in tools_dict:
            return f"Error: Tool '{tool_name}' not found"
        result = tools_dict[tool_name]['function'](**tool_input)
    except TypeError as e:
        # The model produced arguments that do not match the tool signature.
        # Report it back so the model can correct the call.
        return f"Error executing tool '{tool_name}': {str(e)}"
    if inspect.isawaitable(result):
        raise RuntimeError(
            f"Tool '{tool_name}' returned an awaitable but is registered as a "
            "synchronous tool; run it to completion inside tool_function instead"
        )
    return result

def chat_with_agent(
    msg,
    model=DEFAULT_MODEL,
    msg_history=None,
    logging=print,
    tools_available='all',  # Empty list means no tools, 'all' means all tools
    multiple_tool_calls=False,  # Whether to allow multiple tool calls in a single response
    max_tool_calls=60,  # Maximum number of tool calls allowed in a single response, -1 for unlimited
    require_tool=None,  # Editor command(s) that must succeed at least once, e.g. 'str_replace' or ['str_replace', 'create']
):
    if tools_available is None:
        tools_available = []
    # A list of acceptable commands is satisfied by any one of them; a string
    # is satisfied by that single command.
    if isinstance(require_tool, str):
        acceptable_edit_commands = [require_tool]
    elif require_tool:
        acceptable_edit_commands = list(require_tool)
    else:
        acceptable_edit_commands = []
    require_tool_label = " or ".join(f"`{c}`" for c in acceptable_edit_commands)
    get_response_fn = get_response_from_llm
    # Construct message
    if msg_history is None:
        msg_history = []
    new_msg_history = msg_history

    try:
        # Load all tools
        all_tools = load_tools(logging=logging, names=tools_available)
        tools_dict = {tool['info']['name']: tool for tool in all_tools}
        system_msg = f"{get_tooluse_prompt([tool['info'] for tool in all_tools])}\n\n"
        num_tool_calls = 0
        edit_commands_succeeded = set()

        # Call API
        logging(f"Input: {repr(msg)}")
        response, new_msg_history, info = get_response_fn(
            msg=system_msg + msg,
            model=model,
            msg_history=new_msg_history,
        )
        logging(f"Output: {repr(response)}")
        # logging(f"Info: {repr(info)}")

        # Tool use
        tool_uses = check_for_tool_uses(response)
        retry_tool_use = should_retry_tool_use(
            response, tool_uses, info.get("finish_reason")
        )
        require_tool_missing = bool(acceptable_edit_commands) and not any(
            c in edit_commands_succeeded for c in acceptable_edit_commands
        )
        require_tool_nudges = 0
        max_calls_hit = False
        while tool_uses or retry_tool_use or require_tool_missing:
            # Check for max tool calls
            if max_tool_calls > 0 and num_tool_calls >= max_tool_calls:
                logging("Error: Maximum number of tool calls reached.")
                max_calls_hit = True
                break

            # Refuse to end the conversation while no edit has succeeded.
            if require_tool_missing and not tool_uses and not retry_tool_use:
                if require_tool_nudges >= max_tool_calls:
                    logging(
                        f"Error: no successful edit after "
                        f"{require_tool_nudges} reminders, giving up."
                    )
                    max_calls_hit = True
                    break
                require_tool_nudges += 1
                logging(
                    f"Warning: no successful edit yet, "
                    f"asking again (attempt {require_tool_nudges})"
                )
                nudge = (
                    f"You have not made a successful edit yet. Do not describe "
                    f"what you are about to do. Call the `editor` tool with "
                    f"command {require_tool_label} now and apply a small, targeted "
                    f"change. Keep `old_str` short and unique; if a large "
                    f"replacement keeps failing to parse, split it into several "
                    f"smaller edits."
                )
            else:
                nudge = None

            tool_msgs = []

            # Process tool uses
            if tool_uses:
                tool_uses = tool_uses if multiple_tool_calls else tool_uses[:1]
                for tool_use in tool_uses:
                    tool_name = tool_use['tool_name']
                    tool_input = tool_use['tool_input']
                    parse_error = tool_use.get('parse_error')
                    tool_output = process_tool_call(
                        tools_dict, tool_name, tool_input, parse_error
                    )
                    num_tool_calls += 1
                    if edit_succeeded(tool_name, tool_input, tool_output):
                        edit_commands_succeeded.add(tool_input['command'])
                    if parse_error is not None:
                        # The call never parsed, so there is no name or input
                        # to echo back; only the error is meaningful.
                        tool_msg = tool_output
                    else:
                        tool_msg = f'''<json>
    {{
        "tool_name": "{tool_name}",
        "tool_input": {tool_input},
        "tool_output": "{tool_output}"
    }}
    </json>'''.strip()
                    logging(f"Tool output: {repr(tool_msg)}")
                    tool_msgs.append(tool_msg)

            # Check for retry
            if retry_tool_use:
                logging("Error: Output context exceeded. Please try again.")
                tool_msgs.append(
                    "Your previous reply was cut off because it exceeded the "
                    "output limit. Do not write the whole file. Apply small, "
                    "targeted edits with a short <json> tool call instead."
                )

            if nudge is not None:
                tool_msgs.append(nudge)

            # Tell the model how much of its tool budget is left. Without this
            # it cannot plan: it spends the whole budget exploring and is then
            # cut off before applying a change.
            if max_tool_calls > 0:
                tool_msgs.append(
                    f"[Budget] {max_tool_calls - num_tool_calls} of "
                    f"{max_tool_calls} tool calls remaining in this turn."
                )

            # Get tool response
            response, new_msg_history, info = get_response_fn(
                msg=system_msg + '\n\n'.join(tool_msgs),
                model=model,
                msg_history=new_msg_history,
            )
            logging(f"Output: {repr(response)}")

            # Check for next tool use
            tool_uses = check_for_tool_uses(response)
            retry_tool_use = should_retry_tool_use(
                response, tool_uses, info.get("finish_reason")
            )
            require_tool_missing = bool(acceptable_edit_commands) and not any(
                c in edit_commands_succeeded for c in acceptable_edit_commands
            )

        # Budget exhausted: ask for a final answer without any tool calls.
        # Without this the history ends on a tool-call block and callers that
        # expect a {"response": ...} summary (see task_agent.forward) raise
        # "The agent produced no final response in the message history".
        if max_calls_hit:
            logging(
                "Tool call budget exhausted, requesting a final answer."
            )
            wrapup_msg = (
                "You have used up the tool call budget for this turn. Do not "
                "call any more tools. Reply now with your final answer as a "
                "JSON object containing a `response` field describing what you "
                "changed (or why nothing could be changed)."
            )
            response, new_msg_history, info = get_response_fn(
                msg=system_msg + wrapup_msg,
                model=model,
                msg_history=new_msg_history,
            )
            logging(f"Output: {repr(response)}")

        # Final check: if no edit succeeded, add warning to message history
        if acceptable_edit_commands and not any(
            c in edit_commands_succeeded for c in acceptable_edit_commands
        ):
            logging("WARNING: no successful edit was made!")
            warning_msg = (
                f"No successful edit ({require_tool_label}) was made, so no "
                f"change was applied. This generation scores zero."
            )
            new_msg_history.append(
                {"role": "assistant", "text": warning_msg}
            )

    except Exception as e:
        logging(f"Error: {str(e)}")
        raise e

    return new_msg_history
