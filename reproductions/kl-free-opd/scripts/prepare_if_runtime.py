"""Make the verified IF teacher readable by the project's Transformers 4.57.x."""

import os
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1] / "work/inputs/c-mopd"
NAME = "Qwen3-4B-IF-RL-Specialist"
SOURCE = ROOT / "models" / NAME
DESTINATION = ROOT / "runtime" / NAME


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    originals = (
        ROOT / row["local_path"]
        for row in manifest
        if row["repository"] == f"pb09204048/{NAME}"
    )
    for source in originals:
        if source.name == "tokenizer_config.json" or source.parent != SOURCE:
            continue
        target = DESTINATION / source.name
        relative = os.path.relpath(source, start=DESTINATION)
        if target.is_symlink() and os.readlink(target) == relative:
            continue
        target.symlink_to(relative)
    config = json.loads((SOURCE / "tokenizer_config.json").read_text())
    if isinstance(config.get("extra_special_tokens"), list):
        # The specialist was exported with Transformers 5; in 4.57 this key
        # is a role-to-token mapping. The tokens remain in tokenizer.json.
        config.pop("extra_special_tokens")
    temporary = DESTINATION / "tokenizer_config.json.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    temporary.replace(DESTINATION / "tokenizer_config.json")

    model_config = AutoConfig.from_pretrained(DESTINATION, local_files_only=True)
    student = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3-4B", local_files_only=True)
    specialist = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    if student.get_vocab() != specialist.get_vocab():
        raise ValueError("Student and IF specialist token-to-ID maps differ")
    if (student.eos_token_id, student.pad_token_id) != (specialist.eos_token_id, specialist.pad_token_id):
        raise ValueError("Student and IF specialist EOS/PAD IDs differ")
    raw_config = json.loads((SOURCE / "tokenizer.json").read_text())
    for token in raw_config["added_tokens"]:
        if token["special"] and token["id"] not in specialist.all_special_ids:
            if specialist.decode([token["id"]], skip_special_tokens=True):
                raise ValueError(f"Special-token handling changed at token {token['id']}")
    conversations = [[{"role": "user", "content": text}] for text in (
        "List three fruits, one per line. Use no punctuation.",
        "请输出三个质数。不要解释。",
        "def f(x):\n    return x + 1\n",
        "Convert $\\frac{1}{2}$ to a decimal.",
    )]
    options = {"add_generation_prompt": True, "enable_thinking": False}
    if student.apply_chat_template(conversations, **options) != specialist.apply_chat_template(conversations, **options):
        raise ValueError("Sample chat input IDs differ between student and IF specialist")
    if max(student.get_vocab().values()) >= model_config.vocab_size:
        raise ValueError("IF model's output vocabulary cannot score the student's token IDs")
    print(DESTINATION)


if __name__ == "__main__":
    main()
