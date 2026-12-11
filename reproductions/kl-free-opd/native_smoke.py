"""Run a single-GPU diagnostic of sampled-token OPD and BinaryOPD."""

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_policy(path, device):
    return AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    ).to(device).eval()


def score_sampled_tokens(model, ids, attention_mask, prompt_length):
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    logits = model(
        input_ids=ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    ).logits[:, prompt_length - 1 : -1]
    labels = ids[:, prompt_length:]
    return -F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")


def take_step(model, scorer, reward, valid, old_log_probs, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=True)
    probe = model.model.layers[0].self_attn.q_proj.weight
    before = probe.detach().clone()
    new_log_probs = scorer(model)[valid]
    torch.testing.assert_close(new_log_probs.detach(), old_log_probs)
    ratio = (new_log_probs - old_log_probs).exp()
    reward = reward[valid]
    loss = -(ratio * reward).mean()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not torch.isfinite(grad_norm) or grad_norm <= 0:
        raise RuntimeError(f"Unexpected gradient norm: {grad_norm.item()}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        delta = probe - before
        changed = (delta != 0).sum().item()
        if changed == 0:
            raise RuntimeError("The first attention query matrix did not update")
        updated_log_probs = scorer(model)[valid]
        return {
            "loss_before": loss.item(),
            "grad_norm_before_clip": grad_norm.item(),
            "query_weights_changed": changed,
            "query_weights_total": probe.numel(),
            "query_max_abs_change": delta.abs().max().item(),
            "mean_abs_sampled_logp_change": (updated_log_probs - old_log_probs).abs().mean().item(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work_dir = Path(os.environ.get("KL_FREE_WORK_DIR", Path(__file__).resolve().parent / "work"))
    parser.add_argument("--inputs", type=Path, default=work_dir / "inputs")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    student_path = args.inputs / "models/DeepSeek-R1-Distill-Qwen-1.5B"
    teacher_path = args.inputs / "models/JustRL-DeepSeek-1.5B"
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        if (student_path / filename).read_bytes() != (teacher_path / filename).read_bytes():
            raise RuntimeError(f"Student and teacher have different {filename} files")
    data_path = args.inputs / "data/train/DAPO-Math-17k.parquet"
    prompts = pq.read_table(data_path, columns=["prompt"]).slice(0, args.rows)["prompt"].to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(student_path, local_files_only=True, padding_side="left")
    rendered = tokenizer.apply_chat_template(
        prompts, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    prompt_length = batch.input_ids.size(1)
    if prompt_length > 1024:
        raise ValueError(f"Prompt length exceeds the 1024-token limit: {prompt_length}")

    student = load_policy(student_path, device)
    print("Sampling DAPO trajectories from the frozen student", flush=True)
    with torch.no_grad():
        ids = student.generate(
            **batch,
            max_new_tokens=args.new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
        )
        eos_hits = ids[:, prompt_length:].eq(tokenizer.eos_token_id).long()
        valid = (eos_hits.cumsum(dim=-1) - eos_hits).eq(0)
        attention_mask = torch.cat((batch.attention_mask, valid), dim=-1)

        def scorer(model):
            return score_sampled_tokens(model, ids, attention_mask, prompt_length)

        student_log_probs = scorer(student)
        teacher = load_policy(teacher_path, device)
        teacher_log_probs = scorer(teacher)
        del teacher
        log_ratio = teacher_log_probs - student_log_probs
        valid_log_ratio = log_ratio[valid]
        if not torch.isfinite(valid_log_ratio).all():
            raise RuntimeError("Nonfinite sampled teacher/student log ratios")
        opd = log_ratio.masked_fill(~valid, 0)
        binary = log_ratio.sign().masked_fill(~valid, 0)

    print("Applying the OPD update", flush=True)
    result = {
        "diagnostic": "PyTorch model-level smoke test",
        "gpu": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "prompt_token_lengths": batch.attention_mask.sum(dim=-1).tolist(),
        "response_token_lengths": valid.sum(dim=-1).tolist(),
        "responses_ending_at_eos": eos_hits.any(dim=-1).sum().item(),
        "active_tokens": valid_log_ratio.numel(),
        "positive_tokens": (valid_log_ratio > 0).sum().item(),
        "negative_tokens": (valid_log_ratio < 0).sum().item(),
        "tied_tokens": (valid_log_ratio == 0).sum().item(),
        "mean_opd_reward": valid_log_ratio.mean().item(),
        "mean_binary_reward": binary[valid].mean().item(),
        "opd": take_step(student, scorer, opd, valid, student_log_probs[valid], args.learning_rate),
    }
    del student
    print("Reloading the common initialization and applying the BinaryOPD update", flush=True)
    student = load_policy(student_path, device)
    result["binary_opd"] = take_step(student, scorer, binary, valid, student_log_probs[valid], args.learning_rate)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
