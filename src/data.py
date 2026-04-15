import re
import copy
import torch
import pandas as pd
from dataclasses import dataclass
from datasets import load_dataset
from transformers import PreTrainedTokenizer

@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: PreTrainedTokenizer

    def __call__(self, instances):
        
        def _left_pad(seq_list, pad_value):
            """
            seq_list: list of 1D Tensors
            pad_value: value used for padding
            Returns a stacked Tensor with left padding.
            """
            max_length = max(seq.size(0) for seq in seq_list)
            padded_seqs = []
            attention_masks = []
            for seq in seq_list:
                pad_size = max_length - seq.size(0)
                # Create left padding
                left_padding = torch.full((pad_size,), pad_value, dtype=seq.dtype)
                # Concatenate [pad, ..., pad, real_ids]
                padded_seq = torch.cat((left_padding, seq), dim=0)
                padded_seqs.append(padded_seq)

                seq_mask = torch.ones((seq.size(0)), dtype=torch.bool)
                pad_mask = torch.zeros((pad_size), dtype=torch.bool)
                attention_mask = torch.cat((pad_mask, seq_mask), dim=0)
                attention_masks.append(attention_mask)

            return torch.stack(padded_seqs, dim=0), torch.stack(attention_masks, dim=0)
        
        input_ids_list = [torch.as_tensor(instance["input_ids"], dtype=torch.long) for instance in instances]
        input_ids, attention_mask = _left_pad(input_ids_list, self.tokenizer.pad_token_id)

        if "labels" in instances[0].keys():
            labels_list = [torch.as_tensor(instance["labels"], dtype=torch.long) for instance in instances]
            labels, _ = _left_pad(labels_list, -100)
        else:
            labels = input_ids

        if "answer_input_ids" in instances[0].keys():
            answer_input_ids_list = [torch.as_tensor(instance["answer_input_ids"], dtype=torch.long) for instance in instances]
            answer_input_ids, answer_attention_mask = _left_pad(answer_input_ids_list, self.tokenizer.pad_token_id)
            step2latent_list = [instance['step2latent'] for instance in instances]
            max_len = max(len(s2l) for s2l in step2latent_list)
            step2latent_list = [s2l + [-1] * (max_len - len(s2l)) for s2l in step2latent_list]
            step2latent = torch.tensor(step2latent_list)

            return dict(
                input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
                answer_input_ids=answer_input_ids,
                answer_attention_mask=answer_attention_mask,
                step2latent=step2latent
            )
        
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )


def format_query(model_type, tokenizer, query, prompt_context, assis_context):
    if "Instruct" in model_type:
        message = prompt_context + [{"role": "user", "content": query}]
        if assis_context:
            message += [{"role": "assistant", "content": assis_context}]

            return tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True
            )
        
        return tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        if assis_context:
            return f"{tokenizer.bos_token}{query}\n{assis_context}"
        return f"{tokenizer.bos_token}{query}"


def prepare_generation_data(config, tokenizer, training_args):
    """
    Load and prepare dataset for generation.
    """
    def _preprocess_generation_function(dataset):
        formatted_inputs = []
        context_ls = dataset["context"] if "context" in dataset.keys() else [None] * len(dataset["question"])
        for query, context in zip(dataset["question"], context_ls):
            prompt = format_query(
                model_type=config.base_model, 
                tokenizer=tokenizer,
                query=query,
                prompt_context=prompt_context, 
                assis_context=context
            )
            if "<|start_header_id|>system<|end_header_id|>" in prompt:
                prompt = re.sub(r'<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>', '', prompt, flags=re.DOTALL)
            elif "<|im_start|>system" in prompt:
                prompt = re.sub(r'<\|im_start\|>system.*?<\|im_end\|>\n', '', prompt, flags=re.DOTALL)
            
            if config.tuning_type == "text":
                formatted_inputs.append(f"{prompt}")
            elif config.tuning_type == "latent":
                formatted_inputs.append(f"{prompt}{config.bos_token_latent}{config.latent_token * config.num_latent}")

        model_inputs = tokenizer(formatted_inputs, add_special_tokens=False)
        return model_inputs
    
    ds = {
        split: load_dataset("json", data_files=path, split='train') 
        for split, path in config.dataset_path.items()
    }

    prompt_context = []
    if config.with_prompt == "true":
        prompt_df = pd.read_json(config.prompt_path)
        for _, data in prompt_df.iterrows():
            prompt_context.append({"role": "user", "content": data['question']})
            prompt_context.append({"role": "assistant", "content": data['answer']})

    with training_args.main_process_first():
        tokenized_datasets = {}
        for split, dataset in ds.items():
            tokenized_dataset = dataset.map(_preprocess_generation_function, batched=True, num_proc=4)
            tokenized_datasets[split] = tokenized_dataset

    return tokenized_datasets


def prepare_training_data(config, tokenizer, training_args):
    """
    Load and prepare dataset for training.
    """ 
    def _preprocess_text_train(dataset):
        formatted_inputs, prompt_lengths = [], []
        
        for question, answer in zip(dataset['question'], dataset['answer']):
            prompt = format_query(
                model_type=config.base_model, 
                tokenizer=tokenizer,
                query=question,
                prompt_context=[], 
                assis_context=None
            )
            if "<|start_header_id|>system<|end_header_id|>" in prompt:
                prompt = re.sub(r'<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>', '', prompt, flags=re.DOTALL)
            elif "<|im_start|>system" in prompt:
                prompt = re.sub(r'<\|im_start\|>system.*?<\|im_end\|>\n', '', prompt, flags=re.DOTALL)

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            prompt_lengths.append(len(prompt_ids))

            split_answer = answer.split("\n")
            new_answer = [
                f"{config.bos_token_text}{step.strip()}{config.eos_token_text}"
                for step in split_answer[:-1]
            ]
            new_answer = "\n".join(new_answer + [split_answer[-1]])
            formatted_inputs.append(f"{prompt}{new_answer}\n{tokenizer.eos_token}")

        model_inputs = tokenizer(formatted_inputs, add_special_tokens=False)
        labels = copy.deepcopy(model_inputs["input_ids"])
        for label, length in zip(labels, prompt_lengths):
            label[:length] = [-100] * length

        model_inputs["labels"] = labels

        return model_inputs
    
    def _preprocess_latent_train(dataset):
        formatted_inputs, prompt_lengths, answer_inputs, step2latent = [], [], [], []
        
        for question, answer, latent in zip(dataset['question'], dataset['answer'], dataset['latent']):
            answer, latent = answer.strip(), latent.strip()
            latent_piece = f"{config.bos_token_latent}{config.latent_token * config.num_latent}{config.eos_token_latent}"
            latent = latent.replace("<LATENT>", latent_piece)            
            split_latent = latent.split("####")
            answer_step = f"#### {split_latent[-1].strip()}"
            latent_steps = [
                step if step == latent_piece else f"{config.bos_token_text}{step.strip()}{config.eos_token_text}"
                for step in split_latent[0].strip().split("\n")
            ]
            latent_reasoning = "\n".join(latent_steps)
            
            prompt = format_query(
                model_type=config.base_model, 
                tokenizer=tokenizer,
                query=question,
                prompt_context=[], 
                assis_context=None
            )

            if "<|start_header_id|>system<|end_header_id|>" in prompt:
                prompt = re.sub(r'<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>', '', prompt, flags=re.DOTALL)
            elif "<|im_start|>system" in prompt:
                prompt = re.sub(r'<\|im_start\|>system.*?<\|im_end\|>\n', '', prompt, flags=re.DOTALL)

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            prompt_lengths.append(len(prompt_ids))

            formatted_inputs.append(f"{prompt}{latent_reasoning}\n{answer_step.strip()}\n{tokenizer.eos_token}")

            if config.use_distill:
                reasoning_steps = latent.split("\n")
                answer_steps = answer.split("\n")
                s2l = []
                for i, (latent_step, text_step) in enumerate(zip(reasoning_steps, answer_steps)):
                    if latent_step != text_step:
                        s2l.append(i)
                step2latent.append(s2l)

                answer_steps = [
                    step if "####" in step else f"{config.bos_token_text}{step.strip()}{config.eos_token_text}"
                    for step in answer_steps
                ]
                answer = "\n".join(answer_steps) + "\n"
                answer_prompt = format_query(
                    model_type=config.base_model, 
                    tokenizer=tokenizer,
                    query=question,
                    prompt_context=[], 
                    assis_context=answer
                )
                if "<|start_header_id|>system<|end_header_id|>" in answer_prompt:
                    answer_prompt = re.sub(r'<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>', '', answer_prompt, flags=re.DOTALL)
                elif "<|im_start|>system" in answer_prompt:
                    answer_prompt = re.sub(r'<\|im_start\|>system.*?<\|im_end\|>\n', '', answer_prompt, flags=re.DOTALL)

                answer_inputs.append(answer_prompt)

        model_inputs = tokenizer(formatted_inputs, add_special_tokens=False)
        labels = copy.deepcopy(model_inputs["input_ids"])
        latent_related_ids = tokenizer(config.latent_token, add_special_tokens=False)['input_ids'][0]

        for i, (label, length) in enumerate(zip(labels, prompt_lengths)):
            label[:length] = [-100] * length

            for j, token_id in enumerate(model_inputs["input_ids"][i]):
                if token_id == latent_related_ids:
                    label[j] = -100

        model_inputs["labels"] = labels

        if config.use_distill:
            answer_inputs = tokenizer(answer_inputs, add_special_tokens=False)
            model_inputs['answer_input_ids'] = answer_inputs['input_ids']
            model_inputs['answer_attention_mask'] = answer_inputs['attention_mask']
            model_inputs['step2latent'] = step2latent

        return model_inputs

    def _preprocess_valid(dataset):
        formatted_inputs, formatted_labels = [], []
        
        for question, answer in zip(dataset['question'], dataset['answer']):
            prompt = format_query(
                model_type=config.base_model, 
                tokenizer=tokenizer,
                query=question,
                prompt_context=[], 
                assis_context=None
            )
            if "<|start_header_id|>system<|end_header_id|>" in prompt:
                prompt = re.sub(r'<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>', '', prompt, flags=re.DOTALL)
            elif "<|im_start|>system" in prompt:
                prompt = re.sub(r'<\|im_start\|>system.*?<\|im_end\|>\n', '', prompt, flags=re.DOTALL)
                
            if config.tuning_type == "text":
                formatted_inputs.append(f"{prompt}")
            elif config.tuning_type == "latent":
                formatted_inputs.append(f"{prompt}{config.bos_token_latent}{config.latent_token * config.num_latent}")

            formatted_labels.append(f"{answer}{tokenizer.eos_token}")

        model_inputs = tokenizer(formatted_inputs, add_special_tokens=False)
        label_inputs = tokenizer(formatted_labels, add_special_tokens=False)
        model_inputs["labels"] = copy.deepcopy(label_inputs["input_ids"])

        return model_inputs

    ds = {
        split: load_dataset("json", data_files=path, split='train')
        for split, path in config.dataset_path.items()
    }

    with training_args.main_process_first():
        tokenized_datasets = {}
        if config.tuning_type == "text":
            tokenized_datasets['train'] = ds['train'].map(_preprocess_text_train, batched=True, num_proc=4)
        elif config.tuning_type == "latent":
            tokenized_datasets['train'] = ds['train'].map(_preprocess_latent_train, batched=True, num_proc=4)
        
        tokenized_datasets['valid'] = ds['valid'].map(_preprocess_valid, batched=True, num_proc=4)

    return tokenized_datasets
