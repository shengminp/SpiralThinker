import os
import re
import sys
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_PATH = os.path.abspath(os.path.join(SCRIPT_PATH, '../../'))
sys.path.insert(0, ROOT_PATH)

import copy
import torch
import logging
import datasets
import transformers
import numpy as np
import torch.distributed as dist
from torch.distributed import is_initialized, get_rank
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    set_seed,
    GenerationConfig,
    AutoConfig,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
)
from transformers.trainer_utils import get_last_checkpoint

from src import *

logger = logging.getLogger(__name__)

def setup_training_args(config):
    lrm_generation_config = GenerationConfig(
        max_length=None,
        max_new_tokens=config.max_new_tokens,
        do_sample=False,
        use_cache=True
    )

    training_args = SFTTrainingArguments(
        output_dir=config.output_dir,
        eval_strategy=config.all_strategy,
        per_device_train_batch_size=config.per_gpu_batch_size,
        per_device_eval_batch_size=128,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        log_level=config.log_level,
        logging_strategy=config.all_strategy,
        logging_first_step=True,
        logging_steps=2,#config.all_strategy_steps,
        save_strategy=config.all_strategy,
        save_steps=config.all_strategy_steps,
        save_total_limit=5,
        bf16=True,
        ddp_backend="nccl",
        gradient_accumulation_steps=config.grad_accum,
        eval_steps=config.all_strategy_steps,
        disable_tqdm=False,
        load_best_model_at_end=True,
        metric_for_best_model=config.metric_name,
        label_names=["labels"],
        include_for_metrics=['inputs', 'loss'],
        predict_with_generate=True,
        lrm_generation_config=lrm_generation_config
    )
    config.seed = training_args.seed

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()
    
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.bf16}"
    )
    
    return training_args


def setup_model_and_tokenizer(config):
    """
    Setup model and tokenizer based on training configuration.
    """
    # Set seed before initializing model.
    set_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        config.checkpoint_path,
        #cache_dir=config.cache_dir,
        padding_side = "left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_config = AutoConfig.from_pretrained(config.checkpoint_path)
    model_config.num_latent = config.num_latent
    model_config.num_iter = config.num_iter
    model_config.tuning_type = config.tuning_type
    model_config.use_cache = False

    if config.tuning_type == "text":
        num_added_toks = tokenizer.add_special_tokens(
            {"additional_special_tokens": [config.bos_token_text, config.eos_token_text]}
        )
        bot_id = tokenizer.convert_tokens_to_ids(config.bos_token_text)
        eot_id = tokenizer.convert_tokens_to_ids(config.eos_token_text)
        model_config.bot_id = bot_id
        model_config.eot_id = eot_id
    elif config.tuning_type == "latent":
        num_added_toks = tokenizer.add_special_tokens(
            {"additional_special_tokens": [config.latent_token, config.bos_token_latent, config.eos_token_latent]}
        )
        latent_id = tokenizer.convert_tokens_to_ids(config.latent_token)
        bol_id = tokenizer.convert_tokens_to_ids(config.bos_token_latent)
        eol_id = tokenizer.convert_tokens_to_ids(config.eos_token_latent)

        model_config.use_distill = config.use_distill
        model_config.iter_type = config.iter_type
        model_config.distill_type = config.distill_type
        model_config.weight_type = config.weight_type
        model_config.latent_id = latent_id
        model_config.bol_id = bol_id
        model_config.eol_id = eol_id

    if model_config.model_type == "llama":
        model_cls = LlamaForLatentCausalLM
        latent_cls = LlamaLatentAdapter
    elif model_config.model_type == "qwen2":
        model_cls = Qwen2ForLatentCausalLM
        latent_cls = Qwen2LatentAdapter

    model = model_cls.from_pretrained(
        config.checkpoint_path,
        config=model_config,
        #cache_dir=config.cache_dir,
        torch_dtype="auto",
    )

    model.resize_token_embeddings(len(tokenizer))
    model.tokenizer = tokenizer

    if config.tuning_type == "latent":
        with torch.no_grad():
            emb_weight = model.get_input_embeddings().weight
            base_weight = emb_weight[:-num_added_toks]
            target_rms = (base_weight.float().pow(2).mean(dim=-1).sqrt().mean()).item()

        model.model.latent_adapter = latent_cls(
            model_config,
            target_rms=target_rms
        ).to(dtype=model.get_input_embeddings().weight.dtype)
    
    common_lora_kwargs = dict(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=config.lora_inference_mode,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        target_modules=config.lora_target_modules,
    )
    if config.tuning_type == "text":
        lora_config = LoraConfig(
            **common_lora_kwargs,
            trainable_token_indices=[bot_id, eot_id]
        )
        model = get_peft_model(model, lora_config)
    elif config.tuning_type == "latent":
        lora_config = LoraConfig(
            **common_lora_kwargs,
            modules_to_save=config.modules_to_save,
            trainable_token_indices=[latent_id, bol_id, eol_id]
        )
        model = get_peft_model(model, lora_config)

        if config.use_distill:
            model.model.model.frozen_rotary_emb = freeze_module(copy.deepcopy(model.model.model.rotary_emb))
            model.model.model.frozen_layers = freeze_module(copy.deepcopy(model.model.model.layers))
            model.model.model.frozen_norm = freeze_module(copy.deepcopy(model.model.model.norm))

        for param in model.model.model.latent_adapter.parameters():
            param.requires_grad = True
    
    return model, tokenizer


def run_sft(training_args, model, tokenizer, tokenized_datasets):
    """
    Main training loop.
    """

    def _compute_metric_text(total_preds, compute_result=False):
        if is_initialized() and get_rank() != 0:
            return {'accuracy': 0.0}

        pred_ids = np.where(total_preds.predictions != -100, total_preds.predictions, tokenizer.pad_token_id)
        label_ids = np.where(total_preds.label_ids != -100, total_preds.label_ids, tokenizer.pad_token_id)

        pred_tokens = tokenizer.batch_decode(pred_ids, skip_special_tokens=False)
        label_tokens = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        results = []
        eos_token = tokenizer.eos_token
        pad_token = tokenizer.pad_token
        for i, (pred, label) in enumerate(zip(pred_tokens, label_tokens)):
            if "####" in pred:
                pred_step = pred.split("####")
                pre_answer = pred_step[0]
                pre_answer = pre_answer.replace(eos_token, "")

                post_answer = pred_step[1].strip()
                if model.config.model_type == "qwen2":
                    pre_answer = pre_answer.replace(pad_token, "")
                    post_answer = post_answer.replace(pad_token, "")
                
                post_answer = post_answer.split(f"\n{eos_token}")[0]
                post_answer = post_answer.replace(eos_token, "")

                pred_str = f"{pre_answer}####{post_answer}"

                if i == 0:
                    print("----------------")
                    print(pred_str)
                    print("+++++")
                    print(label)
                    print("----------------")
            
                if model.tuning_type == "latent":
                    LATENTS_REGEX = r"(?:<latent>)+"
                    latent_block = rf"<bol>{LATENTS_REGEX}<eol>\n"
                    text_block   = rf"<bot>.*?<eot>\n(?={latent_block})"

                    pattern = re.compile(
                        rf"(?:{latent_block}{text_block})+(?:{latent_block})?",
                        re.DOTALL
                    )
                    if not pattern.search(pre_answer):
                        results.append(0)
                        continue
                
                pred_answer = pred_str.split("####")[1].strip()
                label_answer = label.split("####")[1].strip()
                if pred_answer == label_answer:
                    results.append(1)
                else:
                    results.append(0)
            else:
                results.append(0)

        return {'accuracy': sum(results) / len(results)}
    
    logger.info(f'============ CHECK IMPORTANT INFO =================')
    logger.info(f">> Load model from {config.checkpoint_path} <<")
    logger.info(f">> Tuning type: {model.model.tuning_type}")
    logger.info(f">> Number of latent: {model.model.config.num_latent}")
    if model.model.tuning_type == "latent":
        logger.info(f">> Number of iteration: {model.model.model.num_iter}")
    logger.info(f">> If use cache: {model.model.config.use_cache}")
    logger.info(f">> If tie word embeddings: {model.model.config.tie_word_embeddings}")
    logger.info(f">> Input emb vocab: {model.model.get_input_embeddings().weight.size(0)}")
    logger.info(f">> LM head vocab: {model.model.get_output_embeddings().weight.size(0)}")
    logger.info(f">> Same storage? : {model.model.get_input_embeddings().weight.data_ptr() == model.model.get_output_embeddings().weight.data_ptr()}")
    
    data_collator = {
        "text": DataCollatorForSeq2Seq(tokenizer, padding=True),
        "latent": DataCollatorForSupervisedDataset(tokenizer),
    }
    
    trainer = LRMTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator[model.tuning_type],
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['valid'],
        processing_class=tokenizer,
        compute_metrics=_compute_metric_text
    )

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()
    trainer.save_state()

    peft_model = trainer.model
    peft_model.eval()
    peft_model = peft_model.merge_and_unload(progressbar=True)
    merge_dir = os.path.join(trainer.args.output_dir, "merge")
    peft_model.save_pretrained(merge_dir)
    tokenizer.save_pretrained(merge_dir)


if __name__ == "__main__":
    set_dist_env()

    args = parse_args(use_training_args=True)
    config = SFTConfiguration(**vars(args))
    training_args = setup_training_args(config)
    model, tokenizer = setup_model_and_tokenizer(config)
    data = prepare_training_data(config, tokenizer, training_args)
    run_sft(training_args, model, tokenizer, data)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()