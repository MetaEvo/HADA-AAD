"""Token usage accounting for LLM calls.

Every LLM call appends one JSON line to the file named by the
``HADA_TOKEN_USAGE_FILE`` environment variable. The recorded file is later
aggregated into a per-generation cost report.
"""

import json
import os
import threading

# Prices are in CNY per one million tokens. Cached prompt tokens are billed at
# a discounted cache-hit price by the provider, so they are accounted separately
# from the regular (cache-miss) prompt tokens.
#
# Each model gets its own table instead of one global constant, because every
# experiment already on disk was priced with the model it actually ran on. Editing
# a shared constant would retroactively rewrite those recorded costs.
PRICES_PER_MILLION = {
    # Fixed off-peak reference for new official Flash calls, not an invoice.
    # https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    "deepseek-flash": (1.0, 0.02, 4.0),
    "glm-5.3-flash": (0.8, 0.23, 2.8),
    "deepseek-v4.1-flash-economy": (1.0, 0.02, 4.0),
}

# Fallback for records whose model is missing or unknown. Keeps older runs priced
# the way they were when they were produced.
DEFAULT_PRICES_PER_MILLION = (0.8, 0.23, 2.8)

TOKEN_USAGE_ENV = "HADA_TOKEN_USAGE_FILE"

USAGE_FILE_NAME = "token_usage.jsonl"

_lock = threading.Lock()


def get_usage_file():
    """Return the token usage file path configured for this process."""
    return os.getenv(TOKEN_USAGE_ENV)


def _read_attr(usage, name):
    """Read one field from an SDK usage object or a LiteLLM usage dict."""
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def extract_usage(usage):
    """Extract (prompt_tokens, completion_tokens, cached_prompt_tokens).

    ``cached_prompt_tokens`` is the part of ``prompt_tokens`` that hit the
    provider's prompt cache. OpenAI reports it as
    ``prompt_tokens_details.cached_tokens``; DeepSeek and Volcano Engine report
    it as ``prompt_cache_hit_tokens``.
    """
    if usage is None:
        return 0, 0, 0

    prompt_tokens = int(_read_attr(usage, "prompt_tokens") or 0)
    completion_tokens = int(_read_attr(usage, "completion_tokens") or 0)

    cached_tokens = _read_attr(usage, "prompt_cache_hit_tokens")
    if cached_tokens is None:
        details = _read_attr(usage, "prompt_tokens_details")
        if details is not None:
            cached_tokens = _read_attr(details, "cached_tokens")
    cached_tokens = int(cached_tokens or 0)

    if cached_tokens > prompt_tokens:
        raise ValueError(
            f"cached prompt tokens ({cached_tokens}) exceed total prompt tokens "
            f"({prompt_tokens})"
        )
    return prompt_tokens, completion_tokens, cached_tokens


def record_usage(model, prompt_tokens, completion_tokens, cached_prompt_tokens=0,
                 generation=None):
    """Append one LLM call record to the token usage file.

    ``generation`` is only passed by bridges whose loop knows which generation is
    in flight (see ``baseline/llamea_bridge/llamea_usage_hook.py``). HADA itself
    omits it, so the key is left out rather than written as null.
    """
    path = get_usage_file()
    if not path:
        return
    record = {
        "model": model,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "cached_prompt_tokens": int(cached_prompt_tokens),
    }
    if generation is not None:
        record["generation"] = int(generation)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    line = json.dumps(record) + "\n"
    with _lock:
        with open(path, "a") as f:
            f.write(line)


def summarize_usage_file(path):
    """Return (prompt_tokens, cached_prompt_tokens, completion_tokens, call_count,
    per_model).

    ``per_model`` maps each model seen in the file to its own token counts, so a
    single generation that mixed two models is still priced correctly.
    """
    prompt_tokens = 0
    cached_prompt_tokens = 0
    completion_tokens = 0
    call_count = 0
    per_model = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt = int(record["prompt_tokens"])
            completion = int(record["completion_tokens"])
            cached = int(record.get("cached_prompt_tokens", 0))
            prompt_tokens += prompt
            completion_tokens += completion
            cached_prompt_tokens += cached
            call_count += 1

            model = record.get("model") or ""
            slot = per_model.setdefault(model, [0, 0, 0])
            slot[0] += prompt
            slot[1] += cached
            slot[2] += completion
    return (
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
        call_count,
        per_model,
    )


def cost_from_per_model(per_model):
    """Return (input_cost, cached_input_cost, output_cost) summed over models."""
    input_cost = cached_input_cost = output_cost = 0.0
    for model, (prompt, cached, completion) in per_model.items():
        i, c, o = compute_cost(prompt, cached, completion, model=model)
        input_cost += i
        cached_input_cost += c
        output_cost += o
    return input_cost, cached_input_cost, output_cost


def prices_for_model(model):
    """Return (input, cached_input, output) CNY-per-million for ``model``."""
    if model:
        name = model.split("/", 1)[1] if model.startswith("vol/") else model
        if name in PRICES_PER_MILLION:
            return PRICES_PER_MILLION[name]
    return DEFAULT_PRICES_PER_MILLION


def compute_cost(
    prompt_tokens, cached_prompt_tokens, completion_tokens, model=None
):
    """Return (input_cost, cached_input_cost, output_cost) in CNY.

    Billing follows the provider convention: the cached part of the prompt is
    billed at the discounted cache-hit price, and only the remaining
    cache-miss part is billed at the standard input price.
    """
    if cached_prompt_tokens > prompt_tokens:
        raise ValueError(
            f"cached prompt tokens ({cached_prompt_tokens}) exceed total prompt "
            f"tokens ({prompt_tokens})"
        )
    (
        input_price,
        cached_input_price,
        output_price,
    ) = prices_for_model(model)
    uncached_prompt_tokens = prompt_tokens - cached_prompt_tokens
    input_cost = uncached_prompt_tokens / 1_000_000 * input_price
    cached_input_cost = cached_prompt_tokens / 1_000_000 * cached_input_price
    output_cost = completion_tokens / 1_000_000 * output_price
    return input_cost, cached_input_cost, output_cost


def summarize_generation(root_dir):
    """Aggregate the usage file of one generation.

    Only the usage file placed directly in ``root_dir`` is read. Walking the
    directory recursively would double count, because a generation folder can
    contain a full copy of the repository (and therefore a copy of the outputs
    of every other generation).
    """
    path = os.path.join(root_dir, USAGE_FILE_NAME)
    usage_files = []
    per_model = {}
    if os.path.exists(path):
        (
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            call_count,
            per_model,
        ) = summarize_usage_file(path)
        usage_files.append(USAGE_FILE_NAME)
    else:
        prompt_tokens = 0
        cached_prompt_tokens = 0
        completion_tokens = 0
        call_count = 0

    input_cost, cached_input_cost, output_cost = cost_from_per_model(per_model)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prompt_tokens,
        "uncached_prompt_tokens": prompt_tokens - cached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cache_hit_rate": (
            cached_prompt_tokens / prompt_tokens if prompt_tokens else 0.0
        ),
        "call_count": call_count,
        "input_cost_cny": input_cost,
        "cached_input_cost_cny": cached_input_cost,
        "output_cost_cny": output_cost,
        "total_cost_cny": input_cost + cached_input_cost + output_cost,
        "usage_files": usage_files,
    }


def write_generation_cost(root_dir, output_path):
    """Write the aggregated cost report for one generation to ``output_path``."""
    report = summarize_generation(root_dir)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=4)
    return report


def write_experiment_cost(output_dir, output_path):
    """Write the per-generation and total cost of an experiment.

    Every ``gen_*`` folder is aggregated on its own, then the totals are summed.
    """
    generations = []
    total_prompt_tokens = 0
    total_cached_prompt_tokens = 0
    total_completion_tokens = 0
    total_call_count = 0
    total_input_cost = 0.0
    total_cached_input_cost = 0.0
    total_output_cost = 0.0

    for name in sorted(os.listdir(output_dir)):
        if not name.startswith("gen_"):
            continue
        gen_dir = os.path.join(output_dir, name)
        if not os.path.isdir(gen_dir):
            continue
        report = summarize_generation(gen_dir)
        total_prompt_tokens += report["prompt_tokens"]
        total_cached_prompt_tokens += report["cached_prompt_tokens"]
        total_completion_tokens += report["completion_tokens"]
        total_call_count += report["call_count"]
        # Sum the per-generation costs as computed, so a generation priced under
        # one model keeps its own price even when later generations switch models.
        total_input_cost += report["input_cost_cny"]
        total_cached_input_cost += report["cached_input_cost_cny"]
        total_output_cost += report["output_cost_cny"]
        generations.append({"generation": name, **report})

    input_cost = total_input_cost
    cached_input_cost = total_cached_input_cost
    output_cost = total_output_cost
    summary = {
        "generations": generations,
        "prompt_tokens": total_prompt_tokens,
        "cached_prompt_tokens": total_cached_prompt_tokens,
        "uncached_prompt_tokens": total_prompt_tokens - total_cached_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "cache_hit_rate": (
            total_cached_prompt_tokens / total_prompt_tokens
            if total_prompt_tokens
            else 0.0
        ),
        "call_count": total_call_count,
        "input_cost_cny": input_cost,
        "cached_input_cost_cny": cached_input_cost,
        "output_cost_cny": output_cost,
        "total_cost_cny": input_cost + cached_input_cost + output_cost,
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=4)
    return summary