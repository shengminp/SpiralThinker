import os
import torch
import argparse
import torch.distributed as dist
from contextlib import contextmanager

#### utils for DPP setting ####
def is_dist_env():
    return os.environ.get("WORLD_SIZE", "1") != "1"

def get_rank():
    if is_dist_env() and dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0

def set_dist_env():
    use_dist = is_dist_env()
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))

    if torch.cuda.is_available() and local_rank >= 0:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    elif torch.cuda.is_available():
        device = torch.device("cuda", 0)
        backend = "nccl"
    
    if use_dist:
        dist.init_process_group(backend=backend)
#### utils for DPP setting ####

#### utils for parser ####
def get_base_parser():
    parser = argparse.ArgumentParser(description="Configuration for Finetuning")

    parser.add_argument('--base_model', type=str, required=True, help='Base model name')
    parser.add_argument('--checkpoint_name', type=str, default=None, help='Checkpoint name')
    parser.add_argument('--data_name', type=str, required=True, help='Data name')
    parser.add_argument('--tuning_type', type=str, required=True, help='Tuning type')
    parser.add_argument('--num_latent', type=int, default=4, help='Number of latent token')
    parser.add_argument('--num_iter', type=int, default=4, help='Number of latent iteration')
    parser.add_argument('--per_gpu_batch_size', type=int, required=True, help='Batch size per GPU')
    parser.add_argument('--use_distill', action='store_true', help='If use distill loss')
    parser.add_argument('--iter_type', type=str, default=None, choices=['parallel', 'sequential'], help='Which type to run iteration')
    parser.add_argument('--distill_type', type=str, default=None, choices=['every', 'last'],help='Where to apply distill loss')
    parser.add_argument('--weight_type', type=str, default=None, choices=['softmax', 'uniform'],help='How to apply distill loss')
    return parser

def add_training_args(parser):
    parser.add_argument('--lora_r', type=int, required=True, help='LoRA rank')
    parser.add_argument('--learning_rate', type=float, required=True, help='Learning rate')
    parser.add_argument('--num_train_epochs', type=float, required=True, help='Number of epochs for training')
    parser.add_argument('--grad_accum', type=int, default=1, help='Steps of gradient accumulation')
    return parser

def add_generation_args(parser):
    parser.add_argument('--with_prompt', type=str, required=True, help='If generate with prompt')
    parser.add_argument('--generation_type', type=str, required=True, help='Generation type')
    parser.add_argument('--generation_times', type=int, default=1, help='Generation times')
    return parser

def parse_args(use_training_args=False):
    parser = get_base_parser()
    if use_training_args:
        parser = add_training_args(parser)
    else:
        parser = add_generation_args(parser)
    return parser.parse_args()
#### utils for parser ####

#### utils for model ####
def untie_embed_lm_head(model, tokenizer, num_added_toks):
    if num_added_toks == 0:
        num_added_toks = len(tokenizer) - model.get_input_embeddings().weight.shape[0]

    old_embed = model.get_input_embeddings()
    new_embed = torch.nn.Embedding(
        len(tokenizer),
        old_embed.embedding_dim,
        dtype=old_embed.weight.dtype,
        device=old_embed.weight.device
    )
    with torch.no_grad():
        new_embed.weight[:old_embed.num_embeddings].copy_(old_embed.weight)
        mu = old_embed.weight.float().mean(dim=0)
        std = old_embed.weight.float().std(dim=0).clamp_min(1e-6)
        new_embed.weight[old_embed.num_embeddings:].copy_(
            torch.normal(mu.expand(num_added_toks, -1), std.expand(num_added_toks, -1)).to(old_embed.weight.dtype)
        )
    model.set_input_embeddings(new_embed)

    old_lm_head = model.get_output_embeddings()
    new_lm_head = torch.nn.Linear(
        model.config.hidden_size, 
        len(tokenizer), 
        bias=False,
        dtype=old_lm_head.weight.dtype
    )
    with torch.no_grad():
        new_lm_head.weight[:old_embed.num_embeddings].copy_(old_lm_head.weight)
        mu = old_lm_head.weight.float().mean(dim=0)
        std = old_lm_head.weight.float().std(dim=0).clamp_min(1e-6)
        new_lm_head.weight[old_embed.num_embeddings:].copy_(
            torch.normal(mu.expand(num_added_toks, -1), std.expand(num_added_toks, -1)).to(old_lm_head.weight.dtype)
        )
    model.set_output_embeddings(new_lm_head)

    model.config.vocab_size = len(tokenizer)
    model.tokenizer = tokenizer

    return model, old_embed.num_embeddings

def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False
    module.eval()
    return module

@contextmanager
def temporarily_freeze_module(module):
    old_state = [param.requires_grad for param in module.parameters()]
    try:
        for param in module.parameters():
            param.requires_grad = False
        yield
    finally:
        for param, flag in zip(module.parameters(), old_state):
            param.requires_grad = flag

@contextmanager
def temporarily_eval(*modules):
    prev = [module.training for module in modules]
    for module in modules: module.eval()
    try:
        yield
    finally:
        for module, was_training in zip(modules, prev):
            module.train(was_training)
#### utils for model ####