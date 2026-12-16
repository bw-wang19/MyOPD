"""Experiment-only adapter loaded by the isolated pinned veRL checkout."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from verl import DataProto
from verl.workers.eos_veto_policy import apply_policy


def compute_scores(worker, data, kl_estimator="k1"):
    # Import at call time: this module replaces just compute_consensus_scores.
    from verl.workers.mopd_routing import compute_routed_scores, route_by_ability, validate_config

    cfg = worker.config.get("eos_veto")
    if cfg is None:
        raise ValueError("Missing experiment reward_model.eos_veto configuration")
    if data.meta_info.get("log_prob_top_k", 0) != 0:
        raise ValueError("This experiment requires sampled-token rewards")
    names, default, mapping = validate_config(worker.config)
    if set(names) != {"math", "code", "if"}:
        raise ValueError("Expected exactly math, code and if teachers")
    domains = [str(x) for x in data.non_tensor_batch["ability"]]
    routes = route_by_ability(domains, len(data), mapping, default, True)
    ratios = []
    entropy = None
    for name in names:
        result = compute_routed_scores(worker, data, kl_estimator, force_teacher=name)
        teacher = result.batch["teacher_logp_sampled"].float()
        student = data.batch["old_log_probs"].to(teacher.device).float()
        ratios.append(teacher - student)
        if "teacher_entropy" in result.batch:
            value = result.batch["teacher_entropy"]
            entropy = value.clone() if entropy is None else entropy + value
    stacked = torch.stack(ratios)
    mask = data.batch["response_mask"].to(stacked.device).bool()
    # All ranks must finish scoring before failing on a nonfinite observation.
    bad = (~torch.isfinite(stacked) & mask.unsqueeze(0)).any().long()
    if dist.is_initialized():
        if dist.get_backend() == "nccl" and bad.device.type != "cuda":
            bad = bad.to(torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        raise ValueError("Nonfinite log-ratios on a valid token; refusing biased masking")
    teacher_idx = torch.tensor([names.index(x) for x in routes], device=stacked.device)
    row = torch.arange(len(domains), device=stacked.device)
    domain = stacked[teacher_idx, row]
    is_other = (~torch.nn.functional.one_hot(teacher_idx, len(names)).t().bool()).unsqueeze(-1)
    lo = stacked.masked_fill(~is_other, float("inf")).min(dim=0).values
    hi = stacked.masked_fill(~is_other, -float("inf")).max(dim=0).values
    response_ids = data.batch["responses"].detach().cpu().tolist()
    step = int(data.meta_info.get("global_steps", -1))
    if step < 0:
        raise ValueError("Missing global_steps: deterministic resumed interventions need a step ID")
    rank = dist.get_rank() if dist.is_initialized() else 0
    signature = json.dumps([int(cfg.seed), step, rank, response_ids], separators=(",", ":"))
    random_seed = int.from_bytes(hashlib.sha256(signature.encode()).digest()[:8], "big")
    values, metrics = apply_policy(
        domain.detach().cpu().tolist(), lo.detach().cpu().tolist(), hi.detach().cpu().tolist(),
        response_ids, mask.detach().cpu().tolist(), domains, list(cfg.eos_token_ids),
        arm=str(cfg.arm), epsilon=float(worker.config.consensus_epsilon), seed=random_seed,
        position_bin_size=int(cfg.position_bin_size),
    )
    metrics.update(step=step, rank=rank, experiment_seed=int(cfg.seed))
    per_teacher = []
    bins = int(cfg.position_bin_size)
    for b, label in enumerate(domains):
        sign = domain[b].sign()
        for j, name in enumerate(names):
            if name == routes[b]:
                continue
            veto = (((sign > 0) & (stacked[j, b] <= -float(worker.config.consensus_epsilon)))
                    | ((sign < 0) & (stacked[j, b] >= float(worker.config.consensus_epsilon))))
            for start in range(0, mask.shape[1], bins):
                selected = mask[b, start:start + bins]
                per_teacher.append({"domain": label, "teacher": name, "position_bin": start // bins,
                                    "valid": int(selected.sum().item()),
                                    "vetoed": int((veto[start:start + bins] & selected).sum().item())})
    totals = defaultdict(lambda: {"valid": 0, "vetoed": 0})
    for record in per_teacher:
        group = (record["domain"], record["teacher"], record["position_bin"])
        for key in ("valid", "vetoed"):
            totals[group][key] += record[key]
    metrics["veto_by_teacher"] = [dict(domain=d, teacher=t, position_bin=p, **v)
                                  for (d, t, p), v in sorted(totals.items())]
    metrics["veto_counts_can_overlap"] = True
    metrics["response_lengths"] = [int(x) for x in mask.sum(-1).tolist()]
    directory = Path(str(cfg.metrics_dir))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"rank-{rank}-pid-{os.getpid()}.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(metrics, allow_nan=False) + "\n")
    tensors = {"rm_scores": torch.tensor(values, dtype=torch.float32, device=stacked.device)}
    if entropy is not None:
        tensors["teacher_entropy"] = entropy / len(names)
    return DataProto.from_dict(tensors=tensors)
