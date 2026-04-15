import os
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass, field

from transformers import Seq2SeqTrainingArguments
from transformers.trainer_seq2seq import GenerationConfig

SCRIPT_PATH = os.path.abspath(__file__)
ROOT_PATH = os.path.abspath(os.path.join(SCRIPT_PATH, '../../'))


FILE_MAPPING = {
    "gsm8k_aug": {"train": "train.json", "valid": "valid.json", "test": "test.json"},
    "prosqa": {"train": "train.json", "valid": "valid.json", "test": "test.json"},
    "strategyqa": {"train": "train.json", "valid": "valid.json", "test": "test.json"},
}


@dataclass
class BaseConfiguration:
    base_model: str
    data_name: str
    tuning_type: str
    num_latent: int = -1
    num_iter: int = -1
    per_gpu_batch_size: int = 0
    checkpoint_name: str = None

    learning_rate: float = 0.0
    num_train_epochs: float = 0.0
    max_steps: int = -1
    grad_accum: int = 1
    use_distill: float = False
    iter_type: str = "parallel"
    distill_type: str = "every"
    weight_type: str = "softmax"
    
    all_strategy_steps: int = 200
    all_strategy: str = "steps"
    metric_name: str = "accuracy"
    log_level: str = "info"
    suffix: str = ""
    output_dir: str = "models/"
    dataset_dir: str = "datasets/"
    max_new_tokens: int = 300
    resume_from_checkpoint: str = None

    bos_token_text: str = "<bot>"
    eos_token_text: str = "<eot>"
    latent_token: str = "<latent>"
    bos_token_latent: str = "<bol>"
    eos_token_latent: str = "<eol>"

    def __post_init__(self):
        self.dataset_dir = os.path.abspath(os.path.join(ROOT_PATH, self.dataset_dir, self.data_name))
        self.output_dir = os.path.abspath(os.path.join(ROOT_PATH, self.output_dir, self.data_name, self.base_model))

        self.suffix = self.tuning_type
        if self.tuning_type == "latent":
            if self.num_latent > 0:
                self.suffix += f"+nl_{self.num_latent}"

            self.suffix += f"+iter_{self.num_iter}"
            if self.num_iter > 1:
                self.suffix += f"_{self.iter_type}"
            else:
                self.iter_type = None

            if self.use_distill:
                self.suffix += f"+distill_loss_{self.distill_type}_{self.weight_type}"
            else:
                self.suffix += "+ce_loss"
                self.distill_type = None


@dataclass
class SFTConfiguration(BaseConfiguration):
    lora_r: int = 32
    lora_dropout: float = 0.05
    lora_inference_mode: bool = False
    lora_bias: str = "none"

    def __post_init__(self):
        super().__post_init__()
        self.lora_alpha = self.lora_r * 2
        self.lora_target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

        if self.checkpoint_name is not None:
            self.checkpoint_path = os.path.join(self.output_dir, "text/merge")
        else:
            self.checkpoint_path = self.base_model

        if self.tuning_type == "text":
            if self.data_name == "gsm8k_aug":
                self.max_steps = 15000
                self.all_strategy_steps = 1000
            elif self.data_name == "prosqa":
                self.max_steps = 2100
                self.all_strategy_steps = 100
            elif self.data_name == "strategyqa":
                self.max_steps = 210
                self.all_strategy_steps = 10

            self.num_iter = 1
            self.suffix += f"_{self.lora_r}"
        elif self.tuning_type == "latent":
            if self.data_name == "gsm8k_aug":
                self.max_steps = 26000
                self.all_strategy_steps = 1000
            elif self.data_name == "prosqa":
                self.max_steps = 34000
                self.all_strategy_steps = 1000
            elif self.data_name == "strategyqa":
                self.max_steps = 3200
                self.all_strategy_steps = 100
            self.modules_to_save = ["latent_adapter"]
            
        self.output_dir = os.path.join(self.output_dir, self.suffix)
        self.dataset_path = {
            'train': os.path.join(self.dataset_dir, self.tuning_type, FILE_MAPPING[self.data_name]['train']), 
            'valid': os.path.join(self.dataset_dir, 'text', FILE_MAPPING[self.data_name]['valid'])
        }


@dataclass
class SFTTrainingArguments(Seq2SeqTrainingArguments):
    lrm_generation_config: Optional[Union[str, Path, GenerationConfig]] = field(
        default=None,
        metadata={
            "help": "Model id, file path or url pointing to a GenerationConfig json file, to use during prediction."
        },
    )


@dataclass
class GenerationConfiguration(BaseConfiguration):
    generate_dir: str = "results/"
    with_prompt: str = "true"
    generation_type: str = None
    generation_times: int = 1
    temperature: float = 0.6
    top_p: int = 0.9

    def __post_init__(self):
        super().__post_init__()

        self.dataset_path = {'test': os.path.join(self.dataset_dir, 'text', FILE_MAPPING[self.data_name]['test'])}
        self.prompt_path = os.path.join(self.dataset_dir, "prompt.json")
        self.generate_dir = os.path.abspath(os.path.join(ROOT_PATH, self.generate_dir, self.data_name, self.base_model))

        if self.tuning_type:
            if self.checkpoint_name:
                generate_suffix = f'{self.suffix}_{self.checkpoint_name}_{self.generation_type}'
                self.checkpoint_path = os.path.join(self.output_dir, self.suffix, self.checkpoint_name)
            else:
                generate_suffix = f'{self.suffix}_{self.generation_type}'
                self.checkpoint_path = os.path.join(self.output_dir, self.suffix)
        else:
            generate_suffix = f'{self.generation_type}'
        
        self.generate_path = os.path.join(self.generate_dir, f'{generate_suffix}')
        
        self._create_generate_dir()
    
    def _create_generate_dir(self):
        if not os.path.exists(self.generate_dir):
            os.makedirs(self.generate_dir, exist_ok=True)


@dataclass
class GenerationArguments(Seq2SeqTrainingArguments):
    lrm_generation_config: Optional[Union[str, Path, GenerationConfig]] = field(
        default=None,
        metadata={
            "help": "Model id, file path or url pointing to a GenerationConfig json file, to use during prediction."
        },
    )