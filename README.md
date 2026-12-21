# Qwen2.5-Coder-14B · separating adaptation from evaluation

## Historical run

The [original notebook](Qwen2.5-Coder-14B-Instruct_humaneval_mbpp.ipynb) constructs a training set from 164 HumanEval+ **test** problems and 120 sanitised MBPP training examples. The saved output reports 284 training examples and 257 MBPP test examples used for evaluation during training. The earlier 374/90 split does not describe this run.

Treat adapters produced by that recipe as exposed to HumanEval. Scores on those tasks cannot establish generalisation. Using MBPP test results for early stopping would also compromise the final evaluation. The historical outputs remain intact. Guards block the old mixing, training and destructive backup cells. No checkpoint identifier establishes whether other studies used this adapter.

## Recommended data preparation for new runs

Use a fresh base checkpoint. Provide full, pinned Hugging Face dataset commit IDs in the two shell variables below. The audit checks both test splits and exports only MBPP training and validation conversations.

```bash
python -m unittest -v test_split_audit
python -m pip install datasets
python split_audit.py --mbpp-revision "$MBPP_REV" --humaneval-revision "$HUMANEVAL_REV" --out audit-run
```

Supply `train.jsonl` to the trainer and use `validation.jsonl` for model selection. Freeze the checkpoint before evaluating held-out tasks. Store the model revision, adapter digest and manifest together. Use a fresh directory for each run.

The audit rejects duplicate source IDs, normalised prompts and exact stripped solutions. Review collisions manually. Similar algorithms, paraphrases and pretraining overlap require separate checks. Keep the exported dataset local and observe the source licences. This workflow prepares data only. No new training score is claimed.

## Historical configuration

The following settings describe the original notebook only.

### Model Settings
```python
MODEL_NAME = "unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True
```

### LoRA Parameters
```python
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
```

### Training Hyperparameters
```python
LEARNING_RATE = 5e-5
NUM_TRAIN_EPOCHS = 5
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch = 8
MAX_GRAD_NORM = 0.3
WARMUP_RATIO = 0.03
```

## License

- Qwen2.5-Coder: Apache 2.0
- HumanEval: MIT
- MBPP: Apache 2.0

## Credits

- Unsloth for optimized training
- Qwen Team for base model
- OpenAI for HumanEval
- Google Research for MBPP
