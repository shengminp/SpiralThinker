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

In this phase, a T5 model is fine-tuned using a three-stage process. Run the following command:
```
python finetune.py \
    --base_model $model_name \
    --data_name $data_name \
    --training_type sft \
    --stage_type $stage_type \
    --per_gpu_batch_size $batch_size \
    --num_train_epochs $num_epochs \
    --learning_rate $lr \
    --interval $interval
```
- **$model_name:** Model name from Huggingface ```(google-t5/t5-small, google-t5/t5-base, google-t5/t5-large, google-t5/t5-3b, google-t5/t5-11b)```.
- **$data_name:** Dataset name ```(csqa, obqa, strategyqa)```.
- **$stage_type:** Training stage ```(summarize, recall_summarize, analyze_summarize, recall_analyze_summarize)```.
- **$interval:** Interval value between stages.

**Phase-2: Implicit Reasoning**

In this phase, we refine the reasoning through self-generated data using DPO. Run:
```
python dpo.py \
    --base_model $base_model \
    --ref_model $ref_model \
    --data_name $data_name \
    --training_type dpo \
    --stage_type $stage_type \
    --dpo_iter $dpo_iter \
    --per_gpu_batch_size $per_gpu_batch_size \
    --learning_rate $learning_rate
```
- **$base_name:** Model name ```(google-t5/t5-small, google-t5/t5-base, google-t5/t5-large, google-t5/t5-3b, google-t5/t5-11b)```.
- **$ref_model:** Path to the reference model checkpoint.
- **$data_name:** Dataset name ```(csqa, obqa, strategyqa)```.
- **$stage_type:** Training stage ```(recall, analyze, recall_analyze)```.
- **$dpo_iter:** Current iteration timestamp.

For iterative DPO, use the ```run_dpo.sh``` script.

### :hourglass_flowing_sand: Inference
Use the following command to generate inferences:
```
python generate.py \
    --base_model $base_model \
    --data_name $data_name \
    --training_type $type_name \
    --stage_type $stage_type \
    --dpo_iter $dpo_iter \
    --checkpoint_dir $checkpoint_path\
    --per_gpu_batch_size $batch_size \
    --generation_type $generation_type \
    --generation_file $generation_file \
    --generation_times $generation_times
```
- **$base_name:** Model name ```(google-t5/t5-small, google-t5/t5-base, google-t5/t5-large, google-t5/t5-3b, google-t5/t5-11b)```.
- **$data_name:** Dataset name ```(csqa, obqa, strategyqa)```.
- **$training_type:** Phase type ```(sft, dpo)```.
- **$stage_type:** Inference stage ```(recall, analyze, summarize, recall_summarize, analyze_summarize, recall_analyze, recall_analyze_summarize)```.
- **$dpo_iter:** Iteration timestamp.
- **$generation_type:** Generation type ```(greedy, random)```.
- **$generation_file:** File type ```(test, dpo)```.
- **$generation_times:** Number of generation attempts.

## :page_facing_up: License

This project is licensed under the [MIT](LICENSE) © Shengmin Piao
