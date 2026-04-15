# :loop: SpiralThinker
Official code for "**SpiralThinker: Latent Reasoning through an Iterative Process with Text–Latent Interleaving**"
<img width="1434" height="739" alt="image" src="https://github.com/user-attachments/assets/345beebb-7911-4b62-acf2-891220c97f6c" />

🔥 **Our paper has been accepted to Findings of ACL 2026.**

## :bookmark_tabs: Table of Contents

- :hammer_and_wrench: [Getting Started](#hammer_and_wrench-getting-started)
- :rocket: [Running SpiralThinker](#rocket-running-spiralthinker)
  - :memo: [Prompt Engineering](#memo-prompt-engineering)
  - :dart: [Train SpiralThinker](#dart-train-spiralthinker)
  - :hourglass_flowing_sand: [Inference](#hourglass_flowing_sand-inference)
- :page_facing_up: [License](#page_facing_up-license)

## :hammer_and_wrench: Getting Started

To set up the environment, use the following commands:

```
git clone https://github.com/shengminp/SpiralThinker.git
cd SpiralThinker
conda env create -f environment.yml
```

After installation, your project directory structure should look like this:
    
    .
    ├── datasets
    │   ├── gsm8k_aug
    |   |    ├── text
    |   |    └── latent
    │   ├── prosqa
    |   |    ├── text
    |   |    └── latent
    │   |── strategyqa
    |   |    ├── prompt.json
    |   |    ├── text
    |   |    └── latent
    │   └── data_preprocess.ipynb                   # Handles data preprocess
    ├── models                                      # Stores model checkpoints
    ├── results                                     # Saves generated results during inference
    ├── scripts
    │   ├── finetune.py                             # Handles SpiralThinker training
    │   ├── generate.py                             # Handles data generation
    │   ├── run_finetune.sh                         # Script for training
    │   └── run_generate.sh                         # Script for data generation
    ├── src
    │   ├── __init__.py                             # Handles SpiralThinker training
    │   ├── config.py                               # The configuration for training and generation
    │   ├── data.py                                 # Handles data process
    │   ├── model_llama.py                          # Handles model architecture of llama
    │   ├── model_qwen.py                           # Handles model architecture of qwen
    │   ├── trainer.py                              # Handles the training and generation
    │   └── utils.py                                # Useful function
    ├── environment.yaml
    └── README.md

## :rocket: Running SpiralThinker

### :memo: Data Preprocessing
1. Download the dataset from its official site and place it under ```./datasets/DATASET/```.
   - gsm8k_aug: https://github.com/da03/implicit_chain_of_thought/tree/main/data/gsm8k
   - prosqa: https://github.com/facebookresearch/coconut/tree/main/data
   - strategyqa: https://github.com/eladsegal/strategyqa/tree/main/data/strategyqa
3. Run ```./datasets/data_preprocess.ipynb``` to prepare dataset.
   
### :dart: Train SpiralThinker
**Phase-1: Explicit Reasoning**

In this phase, the model is fine-tuned under explicit reaosning setup. Run the following command:
```
python finetune.py \
    --base_model $model_name \
    --data_name $data_name \
    --per_gpu_batch_size $batch_size \
    --num_train_epochs $num_epoch \
    --lora_r $lora_r \
    --learning_rate $lr \
    --tuning_type 'text'
```
- **$model_name:** Model name from Huggingface ```(meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B-Instruct)```.
- **$data_name:** Dataset name ```(gsm8k_aug, prosqa, strategyqa)```.

**Phase-2: Implicit Reasoning**

In this phase, the model is fine-tuned under implicit reaosning setup. Run the following command:
```
python finetune.py \
    --base_model $model_name \
    --data_name $data_name \
    --per_gpu_batch_size $batch_size \
    --num_train_epochs $num_epoch \
    --lora_r $lora_r \
    --learning_rate $lr \
    --tuning_type 'latent' \
    --num_latent $num_latent \
    --num_iter $num_iter \
    --use_distill \
    --iter_type $iter_type \
    --distill_type $distill_type \
    --weight_type $weight_type \
    --checkpoint_name $text_checkpoint_dir
```
- **$model_name:** Model name from Huggingface ```(meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B-Instruct)```.
- **$data_name:** Dataset name ```(gsm8k_aug, prosqa, strategyqa)```.
- **$num_latent:** The number of latent tokens.
- **$num_iter:** The number of iterations for a single latent step.
- **$iter_type:** The method of running iterations ```(sequential, parallel)```.
- **$distill_type:** The part to be distilled ```(every, last)```.
- **$weight_type:** The weighting scheme applied to latent step ```(softmax, uniform)```.

### :hourglass_flowing_sand: Inference
Use the following command to generate inferences in latent model:
```
python generate.py \
    --base_model $base_model \
    --data_name $data_name \
    --tuning_type 'latent' \
    --num_latent $num_latent \
    --num_iter $num_iter \
    --use_distill \
    --iter_type $iter_type \
    --distill_type $distill_type \
    --weight_type $weight_type \
    --per_gpu_batch_size $batch_size \
    --with_prompt $with_prompt \
    --generation_type $generation_type \
    --generation_times $generation_times
```
- **$model_name:** Model name from Huggingface ```(meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B-Instruct)```.
- **$data_name:** Dataset name ```(gsm8k_aug, prosqa, strategyqa)```.
- **$num_latent:** The number of latent tokens.
- **$num_iter:** The number of iterations for a single latent step.
- **$iter_type:** The method of running iterations ```(sequential, parallel)```.
- **$distill_type:** The part to be distilled ```(every, last)```.
- **$weight_type:** The weighting scheme applied to latent step ```(softmax, uniform)```.
- **with_prompt:** If use external prompt ```(true, false)```.
- **$generation_type:** Generation type ```(greedy, random)```.
- **$generation_times:** Number of generation attempts.

## :page_facing_up: License

This project is licensed under the [MIT](LICENSE) © Shengmin Piao
