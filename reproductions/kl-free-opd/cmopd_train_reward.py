"""Placeholder for the trainer's auxiliary correctness metric.

Training uses the reward worker's token scores. Dataset judges run in the
separate evaluation job, where generated code can be isolated.
"""


def default_compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return 0.0
