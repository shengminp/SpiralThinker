import os
import sys
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_PATH = os.path.abspath(os.path.join(SCRIPT_PATH, '../../'))
sys.path.insert(0, ROOT_PATH)

import sys
import json
import torch
import logging
import datasets
import transformers
import numpy as np
import pandas as pd
import torch.distributed as dist
from peft import PeftConfig, PeftModel
from transformers import (
    set_seed,
    AutoModelForCausalLM,
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    DataCollatorWithPadding
)

from src import *

logger = logging.getLogger(__name__)

def setup_generation_args(config):
    if config.generation_type == "greedy":
        lrm_generation_config = GenerationConfig(
            max_length=None,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            use_cache=True
        )
    else:
        lrm_generation_config = GenerationConfig(
            max_length=None,
            max_new_tokens=config.max_new_tokens,
            do_sample=True,
            use_cache=True,
            temperature=config.temperature,
            top_p=config.top_p
        )

    generation_args = GenerationArguments(
        output_dir=config.output_dir,
        per_device_eval_batch_size=config.per_gpu_batch_size,
        log_level=config.log_level,
        logging_strategy=config.all_strategy,
        metric_for_best_model=config.metric_name,
        disable_tqdm=False,
        remove_unused_columns=True,
        predict_with_generate=True,
        lrm_generation_config=lrm_generation_config
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if generation_args.should_log:
        transformers.utils.logging.set_verbosity_info()
    
    log_level = generation_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {generation_args.local_rank}, device: {generation_args.device}, n_gpu: {generation_args.n_gpu}"
    )
    
    return generation_args


def setup_model_and_tokenizer(config, world_rank):
    """
    Setup model and tokenizer based on generation configuration.
    """
    # Set seed before initializing model.
    set_seed(generation_args.seed)

    if config.tuning_type is None:
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            #cache_dir=config.cache_dir,
            torch_dtype="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config.base_model,
            #cache_dir=config.cache_dir,
            padding_side="left"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        return model, tokenizer
    
    merge_dir = os.path.join(config.checkpoint_path, 'merge')
    if world_rank == 0 and not os.path.isdir(merge_dir):
        tokenizer = AutoTokenizer.from_pretrained(
            config.checkpoint_path,
            padding_side="left"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        peft_config = PeftConfig.from_pretrained(config.checkpoint_path)
        base_config = AutoConfig.from_pretrained(peft_config.base_model_name_or_path)
        base_config.tuning_type = config.tuning_type
        base_config.num_latent = 0 if config.tuning_type == "text" else config.num_latent
        base_config.num_iter = 0 if config.tuning_type == "text" else config.num_iter

        if config.tuning_type == "latent":
            base_config.use_distill = config.use_distill
            base_config.iter_type = config.iter_type
            base_config.distill_type = config.distill_type
            model_config.weight_type = config.weight_type

        if base_config.model_type == "llama":
            model_cls = LlamaForLatentCausalLM
            latent_cls = LlamaLatentAdapter
        elif base_config.model_type == "qwen2":
            model_cls = Qwen2ForLatentCausalLM
            latent_cls = Qwen2LatentAdapter
        
        base_model = model_cls.from_pretrained(
            peft_config.base_model_name_or_path,
            config=base_config,
            torch_dtype="auto"
        )

        with torch.no_grad():
            emb_weight = base_model.get_input_embeddings().weight
            target_rms = emb_weight.float().pow(2).mean(dim=-1).sqrt().mean().item()

        base_model.model.latent_adapter = latent_cls(
            base_model.config, target_rms=target_rms
        ).to(dtype=base_model.get_input_embeddings().weight.dtype)
        
        if base_model.get_input_embeddings().weight.shape[0] != len(tokenizer):
            base_model.resize_token_embeddings(len(tokenizer))
        
        peft_model = PeftModel.from_pretrained(
            model=base_model,
            model_id=config.checkpoint_path,
            config=peft_config,
            torch_dtype="auto"
        )
        peft_model = peft_model.merge_and_unload(progressbar=True)

        peft_model.config.vocab_size = peft_model.get_input_embeddings().weight.shape[0]
        if config.tuning_type == "text":
            peft_model.config.bot_id = tokenizer.convert_tokens_to_ids(config.bos_token_text)
            peft_model.config.eot_id = tokenizer.convert_tokens_to_ids(config.eos_token_text)
        elif config.tuning_type == "latent":
            peft_model.config.bot_id = tokenizer.convert_tokens_to_ids(config.bos_token_text)
            peft_model.config.eot_id = tokenizer.convert_tokens_to_ids(config.eos_token_text)
            peft_model.config.latent_id = tokenizer.convert_tokens_to_ids(config.latent_token)
            peft_model.config.bol_id = tokenizer.convert_tokens_to_ids(config.bos_token_latent)
            peft_model.config.eol_id = tokenizer.convert_tokens_to_ids(config.eos_token_latent)

        peft_model.save_pretrained(merge_dir)
        tokenizer.save_pretrained(merge_dir)

        del peft_model, base_model
        torch.cuda.empty_cache()
    dist.barrier()

    tokenizer = AutoTokenizer.from_pretrained(
        merge_dir,
        padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if "Llama" in config.checkpoint_path:
        model_cls = LlamaForLatentCausalLM
    elif "Qwen" in config.checkpoint_path:
        model_cls = Qwen2ForLatentCausalLM

    model = model_cls.from_pretrained(
        merge_dir,
        torch_dtype="auto",
    )
    
    model.config.use_cache = True
    model.tokenizer = tokenizer

    model.eval()
    return model, tokenizer
    

def pred2text(total_preds, config, tokenizer):
    pred_ids = np.where(total_preds.predictions != -100, total_preds.predictions, tokenizer.pad_token_id)
    pred_tokens = tokenizer.batch_decode(pred_ids, skip_special_tokens=False)
    predictions = []
    eos_token = tokenizer.eos_token
    pad_token = tokenizer.pad_token
    for pred in pred_tokens:
        if "Llama" in tokenizer.name_or_path:
            pred_str = pred.split("<|start_header_id|>assistant<|end_header_id|>\n\n")
        elif "Qwen" in tokenizer.name_or_path:
            pred_str = pred.split("<|im_start|>assistant\n")

        if config.with_prompt == "true":
            pred_str = pred_str[9]
        elif config.with_prompt == "false":
            pred_str = pred_str[1]

        if config.tuning_type == "text" or config.tuning_type == "latent":
            if "####" in pred_str:
                pred_step = pred_str.split("####")
                pre_answer = pred_step[0].strip()
                pre_answer = pre_answer.replace(eos_token, "")

                post_answer = pred_step[1].strip()
                if "Qwen" in tokenizer.name_or_path:
                    pre_answer = pre_answer.replace(pad_token, "")
                    post_answer = post_answer.replace(pad_token, "")
                post_answer = post_answer.split(f"\n{eos_token}")[0].strip()
                post_answer = post_answer.replace(eos_token, "")

                pred_str = f"{pre_answer}####{post_answer}"

        predictions.append(pred_str)

    return {'prediction': predictions}


def run_generation(generation_args, config, model, tokenizer, test_dataset):
    """
    Main generation loop.
    """
    trainer = LRMTrainer(
        model=model,
        args=generation_args,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        train_dataset=None,
        eval_dataset=None,
        processing_class=tokenizer,
    )

    logger.info(f'============ CHECK IMPORTANT INFO =================')
    logger.info(f">> Load model from {config.checkpoint_path} <<")
    logger.info(f">> Save result to {config.generate_path}.json <<")

    for num in range(config.generation_times):
        logger.info(f"============ Generate for {num+1} time ============")
        torch.cuda.empty_cache()
        #test_dataset = test_dataset.select(range(32))
        test_preds = trainer.predict(test_dataset)
        
        if trainer.is_world_process_zero():
            total_results = pred2text(test_preds, config, tokenizer)
            result_df = pd.DataFrame({
                'question': test_dataset['question'],
                'answer': test_dataset['answer'],
                'pred': total_results['prediction']
            })

    if trainer.is_world_process_zero():
        with open(f"{config.generate_path}.json", 'w') as f:
            json.dump(result_df.to_dict(orient='records'), f, indent=4)


if __name__ == "__main__":
    set_dist_env()
    world_rank = get_rank()

    args = parse_args(use_training_args=False)
    config = GenerationConfiguration(**vars(args))
    generation_args = setup_generation_args(config)
    model, tokenizer = setup_model_and_tokenizer(config, world_rank)
    data = prepare_generation_data(config, tokenizer, generation_args)
    run_generation(generation_args, config, model, tokenizer, data['test'])

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


'''
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun \
    --nproc_per_node 4 generate.py \
    --base_model meta-llama/Llama-3.2-1B-Instruct \
    --data_name "strategyqa" \
    --tuning_type "text" \
    --per_gpu_batch_size 128 \
    --with_prompt "false" \
    --generation_type "greedy" \
    --generation_times 1

CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun \
    --nproc_per_node 4 generate.py \
    --base_model meta-llama/Llama-3.2-1B-Instruct \
    --data_name "gsm8k_aug" \
    --checkpoint_name "checkpoint-18000" \
    --tuning_type "latent" \
    --num_latent 5 \
    --num_iter 7 \
    --per_gpu_batch_size 128 \
    --with_prompt "false" \
    --generation_type "greedy" \
    --generation_times 1


CUDA_VISIBLE_DEVICES=2 \
torchrun \
    --standalone generate.py \
    --base_model meta-llama/Llama-3.2-1B-Instruct \
    --data_name "gsm8k_aug" \
    --checkpoint_name "checkpoint-16000" \
    --tuning_type "latent" \
    --num_latent 4 \
    --num_iter 4 \
    --use_distill \
    --iter_type "parallel" \
    --distill_type "last" \
    --per_gpu_batch_size 128 \
    --with_prompt "false" \
    --generation_type "greedy" \
    --generation_times 1

CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun \
    --nproc_per_node 4 generate.py \
    --base_model meta-llama/Llama-3.2-1B-Instruct \
    --data_name "prosqa" \
    --tuning_type "latent" \
    --num_latent 5 \
    --num_iter 9 \
    --per_gpu_batch_size 128 \
    --with_prompt "false" \
    --generation_type "greedy" \
    --generation_times 1

CUDA_VISIBLE_DEVICES=2,3 \
torchrun \
    --nproc_per_node 2 generate.py \
    --base_model meta-llama/Llama-3.2-1B-Instruct \
    --data_name "gsm8k_aug" \
    --tuning_type "latent" \
    --num_latent 4 \
    --num_iter 4 \
    --use_distill \
    --iter_type "parallel" \
    --distill_type "every" \
    --per_gpu_batch_size 128 \
    --with_prompt "false" \
    --generation_type "greedy" \
    --generation_times 1
'''