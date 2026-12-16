"""Capture generation metadata without changing sampling, rewards or token masks."""


def generation_metadata(outputs):
    result = {k: [] for k in ("eos_veto_generated_tokens", "eos_veto_stopped",
                              "eos_veto_hit_length_cap", "eos_veto_last_token_id")}
    for output in outputs:
        for sample in output.outputs:
            ids = sample.token_ids
            if sample.finish_reason not in ("stop", "length"):
                raise ValueError(f"Unexpected generation finish reason: {sample.finish_reason}")
            result["eos_veto_generated_tokens"].append(len(ids))
            result["eos_veto_stopped"].append(int(sample.finish_reason == "stop"))
            result["eos_veto_hit_length_cap"].append(int(sample.finish_reason == "length"))
            result["eos_veto_last_token_id"].append(int(ids[-1]) if ids else -1)
    return result


def configure_rollout(text):
    from prepare_runtime import replace_once
    anchor = "            response = pad_2d_list_to_length(response, self.pad_token_id, max_length=padding_max_length).to("
    addition = '''            if prompts.meta_info.get("validate", False):
                from verl.workers.eos_veto_capture import generation_metadata
                for key, values in generation_metadata(outputs).items():
                    non_tensor_batch[key] = np.asarray(values)

'''
    return replace_once(text, anchor, addition + anchor)


def configure_trainer(text):
    from prepare_runtime import replace_once
    anchor = "            sample_outputs.extend(output_texts)"
    addition = '''
            for key in ("eos_veto_generated_tokens", "eos_veto_stopped",
                        "eos_veto_hit_length_cap", "eos_veto_last_token_id"):
                if key not in test_output_gen_batch.non_tensor_batch:
                    raise ValueError("Missing experiment validation generation metadata: " + key)
                reward_extra_infos_dict[key].extend(test_output_gen_batch.non_tensor_batch[key].tolist())
'''
    return replace_once(text, anchor, anchor + addition)
