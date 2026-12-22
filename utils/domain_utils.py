"""Domain registry for the HADA optimization domains."""

SUPPORTED_DOMAINS = ["bbob_unconstrained", "bbob_constrained", "metabox_mo"]


def _check(domain):
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unknown domain '{domain}'")


def get_domain_score_key(domain):
    _check(domain)
    return "score"


def get_domain_splits(domain, eval_test=False):
    _check(domain)
    # HADA evolution only uses train + validate and never reads the test set.
    # Test evaluation is only reachable through run_test_eval.py, so requesting
    # eval_test here is a programming error rather than something to ignore.
    if eval_test:
        raise ValueError(
            f"eval_test is not supported for domain '{domain}'; "
            "use run_test_eval.py to evaluate on the test split"
        )
    return ["train", "validate"]


def get_domain_eval_split(domain):
    """Split used for scoring / parent selection."""
    _check(domain)
    return "validate"


def can_domain_ensembled(domain):
    _check(domain)
    return False


def get_domain_eval_subset(domain):
    _check(domain)
    return ""


def get_domain_test_subset(domain):
    _check(domain)
    return ""


def get_domain_stagedeval_samples(domain):
    _check(domain)
    return -1


def get_domain_stagedeval_frac(domain):
    _check(domain)
    return 1.0


def has_domain_val_subset(domain):
    _check(domain)
    return True
