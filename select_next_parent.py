import random

from utils.gl_utils import (
    get_node_metadata_key,
    is_starting_node,
)


def select_next_parent(archive, output_dir, domains):
    """
    Selects the next parent to continue open-ended exploration.

    Candidate filtering uses scores, but the final choice is deliberately
    random among the valid candidates: this function exists so the hyper agent
    can rewrite it to implement a smarter selection strategy, and a random
    starting point is the least biased baseline.

    Args:
        archive (list): List of generations in the archive.
        output_dir (str): Output directory for the generation.
        domains (list): List of domains to consider.

    Returns:
        str: The selected parent.
    """
    candidates = []
    for genid in archive:
        valid_parent = (
            get_node_metadata_key(output_dir, genid, "valid_parent")
            if not is_starting_node(genid)
            else True
        )
        if not valid_parent:
            continue
        candidates.append(genid)

    if not candidates:
        raise ValueError("No valid parent found in archive.")

    return random.choice(candidates)