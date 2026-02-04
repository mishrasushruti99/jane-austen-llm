"""
Fine-tuning Mistral 7B with PEFT Techniques on Jane Austen Dataset
Kaggle Notebook - Install required packages first in separate cells:
!pip install -q transformers peft accelerate datasets
!pip uninstall -y bitsandbytes
"""

# ============================================================================
# BITSANDBYTES FIX - Must be at the very top, BEFORE importing transformers
# ============================================================================
import sys
import types

# Create mock nn submodule with required classes
mock_nn = types.ModuleType('bitsandbytes.nn')
mock_nn.Linear4bit = type('Linear4bit', (), {})
mock_nn.Linear8bitLt = type('Linear8bitLt', (), {})

# Create main bitsandbytes module
mock_bnb = types.ModuleType('bitsandbytes')
mock_bnb.__spec__ = types.SimpleNamespace(
    name='bitsandbytes',
    loader=None,
    origin='mock',
    submodule_search_locations=[]
)
mock_bnb.__version__ = '0.43.0'
mock_bnb.__file__ = 'mock'
mock_bnb.nn = mock_nn

# Add to sys.modules
sys.modules['bitsandbytes'] = mock_bnb
sys.modules['bitsandbytes.nn'] = mock_nn

# ============================================================================
# IMPORTS
# ============================================================================
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    PrefixTuningConfig,
    PromptTuningConfig,
    TaskType,
)
from datasets import Dataset as HFDataset
import pandas as pd

# ============================================================================
# GPU CHECK
# ============================================================================
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================================
# 1. DATA PREPARATION
# ============================================================================

def prepare_dataset(jsonl_files, tokenizer, max_length=512):
    """Prepare dataset for HuggingFace Trainer"""
    data = []
    
    print(f"Loading {len(jsonl_files)} JSONL files...")
    for i, file_path in enumerate(jsonl_files, start=1):
        count = 0
        with open(file_path, 'r') as f:
            content = f.read().strip()
            
            # Try parsing as JSON array first
            try:
                items = json.loads(content)
                if isinstance(items, list):
                    for item in items:
                        prompt = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['response']}"
                        data.append({'text': prompt})
                        count += 1
                else:
                    # Single JSON object
                    prompt = f"### Instruction:\n{items['instruction']}\n\n### Response:\n{items['response']}"
                    data.append({'text': prompt})
                    count = 1
            except json.JSONDecodeError:
                # Try parsing as JSONL (one JSON per line)
                f.seek(0)
                for line_num, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:  # Skip empty lines
                        continue
                    try:
                        item = json.loads(line)
                        prompt = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['response']}"
                        data.append({'text': prompt})
                        count += 1
                    except json.JSONDecodeError as e:
                        print(f"    Warning: Skipping line {line_num} in {file_path} - {e}")
                        continue
        
        print(f"  [{i}/{len(jsonl_files)}] Loaded {count} entries from {file_path}")
    
    print(f"Total instruction-response pairs loaded: {len(data)}")
    
    df = pd.DataFrame(data)
    dataset = HFDataset.from_pandas(df)
    
    def tokenize_function(examples):
        encodings = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding='max_length'
        )
        encodings['labels'] = encodings['input_ids'].copy()
        return encodings
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset


# ============================================================================
# 2. MODEL LOADING
# ============================================================================

def load_model_and_tokenizer(model_name="mistralai/Mistral-7B-v0.1"):
    """Load model without quantization"""
    
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading model from {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    print("Enabling gradient checkpointing...")
    model.gradient_checkpointing_enable()
    
    return model, tokenizer


# ============================================================================
# 3. PEFT TECHNIQUE 1: LoRA (Low-Rank Adaptation)
# ============================================================================

def setup_lora(model, r=16, lora_alpha=32, lora_dropout=0.05):
    """Configure LoRA for parameter-efficient fine-tuning"""
    
    lora_config = LoraConfig(
        r=r,  # Rank of update matrices
        lora_alpha=lora_alpha,  # Scaling factor
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Attention modules
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


# ============================================================================
# 4. PEFT TECHNIQUE 2: Prefix Tuning
# ============================================================================

def setup_prefix_tuning(model, num_virtual_tokens=20):
    """Configure Prefix Tuning"""
    
    prefix_config = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=num_virtual_tokens,
        encoder_hidden_size=model.config.hidden_size,
        prefix_projection=True
    )
    
    model = get_peft_model(model, prefix_config)
    model.print_trainable_parameters()
    
    return model


# ============================================================================
# 5. PEFT TECHNIQUE 3: Prompt Tuning
# ============================================================================

def setup_prompt_tuning(model, num_virtual_tokens=20):
    """Configure Prompt Tuning"""
    
    prompt_config = PromptTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=num_virtual_tokens,
        prompt_tuning_init="TEXT",
        prompt_tuning_init_text="Analyze emotional expression in Jane Austen's style:",
        tokenizer_name_or_path="mistralai/Mistral-7B-v0.1"
    )
    
    model = get_peft_model(model, prompt_config)
    model.print_trainable_parameters()
    
    return model


# ============================================================================
# 6. TRAINING CONFIGURATION
# ============================================================================

def get_training_args(output_dir, technique_name, num_epochs=3):
    """Get training arguments"""
    
    training_args = TrainingArguments(
        output_dir=f"{output_dir}/{technique_name}",
        # num_train_epochs=num_epochs,
        max_steps=10,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        fp16=True,
        save_total_limit=2,
        logging_steps=10,
        save_steps=100,
        warmup_steps=50,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to="none",
        gradient_checkpointing=True,
        max_grad_norm=0.3,
    )
    
    return training_args


# ============================================================================
# 7. MAIN TRAINING FUNCTION
# ============================================================================

def train_with_peft(technique='lora', jsonl_files=None, output_dir='./austen_models'):
    """
    Main training function
    
    Args:
        technique: 'lora', 'prefix', or 'prompt'
        jsonl_files: List of paths to JSONL files
        output_dir: Directory to save models
    """
    
    print(f"\n{'='*70}")
    print(f"Training with {technique.upper()} technique")
    print(f"{'='*70}\n")
    
    # Load model and tokenizer
    print("Loading base model...")
    model, tokenizer = load_model_and_tokenizer()
    
    # Apply PEFT technique
    print(f"Applying {technique.upper()}...")
    if technique == 'lora':
        model = setup_lora(model)
    # elif technique == 'prefix':
    #     model = setup_prefix_tuning(model)
    # elif technique == 'prompt':
    #     model = setup_prompt_tuning(model)
    else:
        raise ValueError(f"Unknown technique: {technique}")
    
    # Prepare dataset
    print("Preparing dataset...")
    train_dataset = prepare_dataset(jsonl_files, tokenizer)
    
    # Training arguments
    training_args = get_training_args(output_dir, technique)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save model
    save_path = f"{output_dir}/{technique}_final"
    trainer.save_model(save_path)
    print(f"\nModel saved to {save_path}")
    
    return model, tokenizer


# ============================================================================
# 8. INFERENCE FUNCTION
# ============================================================================

def generate_response(model, tokenizer, instruction, max_length=256):
    """Generate response for a given instruction"""
    
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_return_sequences=1,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("### Response:\n")[-1].strip()
    
    return response


# ============================================================================
# 9. USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    
    # List your JSONL files - UPDATE THESE PATHS TO MATCH YOUR DATASET
    jsonl_files = [
        '/kaggle/input/jane-austen/emma.jsonl',
        '/kaggle/input/jane-austen/pride_and_prejudice.jsonl',
        '/kaggle/input/jane-austen/sense_and_sensibility.jsonl',
        '/kaggle/input/jane-austen/lady_susan.jsonl',
        '/kaggle/input/jane-austen/mansfield_park.jsonl',
        '/kaggle/input/jane-austen/persuasion.jsonl',
        '/kaggle/input/jane-austen/love_and_friendship.jsonl',
        '/kaggle/input/jane-austen/northanger_abbey.jsonl',
    ]
    
    # Train with each technique
    # techniques = ['lora', 'prefix', 'prompt']
    techniques = ['lora']
    for technique in techniques:
        model, tokenizer = train_with_peft(
            technique=technique,
            jsonl_files=jsonl_files,
            output_dir='/kaggle/working/austen_models'
        )
        
        # Test inference
        test_instruction = "Describe emotional conflict in social interaction."
        response = generate_response(model, tokenizer, test_instruction)
        print(f"\n{technique.upper()} Response:")
        print(response)
        print("\n" + "="*70 + "\n")
        
        # Clear memory
        del model
        torch.cuda.empty_cache()
    
    print("All training complete!")


# ============================================================================
# 10. COMPARISON METRICS
# ============================================================================

def compare_techniques(models_dir='/kaggle/working/austen_models'):
    """Compare trainable parameters across techniques"""
    
    from peft import PeftModel
    
    # techniques = ['lora', 'prefix', 'prompt']
    techniques = ['lora']
    print("\nPEFT Techniques Comparison:")
    print("="*70)
    
    for technique in techniques:
        model_path = f"{models_dir}/{technique}_final"
        
        # Load base model
        base_model, _ = load_model_and_tokenizer()
        
        # Load PEFT model
        peft_model = PeftModel.from_pretrained(base_model, model_path)
        
        # Count parameters
        total_params = sum(p.numel() for p in peft_model.parameters())
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        
        print(f"\n{technique.upper()}:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
        
        del peft_model, base_model
        torch.cuda.empty_cache()


# ============================================================================
# QUICK TEST - Run this to test a single technique
# ============================================================================

def quick_test():
    """Quick test with a single file and technique"""
    
    # Test with just one file
    test_files = ['/kaggle/input/jane-austen/emma.jsonl']
    
    # Train with LoRA only
    model, tokenizer = train_with_peft(
        technique='lora',
        jsonl_files=test_files,
        output_dir='/kaggle/working/test_model'
    )
    
    # Test a few prompts
    test_prompts = [
        "Describe a formal social gathering.",
        "Express romantic tension between two characters.",
        "Write about a misunderstanding in polite society."
    ]
    
    print("\n" + "="*70)
    print("TEST RESULTS")
    print("="*70)
    
    for prompt in test_prompts:
        print(f"\nPrompt: {prompt}")
        response = generate_response(model, tokenizer, prompt)
        print(f"Response: {response}")
        print("-"*70)

# Uncomment to run quick test:
# quick_test()


# ============================================================================
# INFERENCE FROM SAVED CHECKPOINT
# ============================================================================

from peft import PeftModel
import torch

# 1. Load base model and tokenizer
print("Loading base model...")
base_model, tokenizer = load_model_and_tokenizer()

model = PeftModel.from_pretrained(
    base_model,
    '/kaggle/working/austen_models/lora/checkpoint-70',
    device_map="auto",              # automatically place layers on GPU/CPU
    offload_folder="/kaggle/working/offload",      # 🔴 REQUIRED
    torch_dtype=torch.float16,      # save memory
    low_cpu_mem_usage=True          # efficient CPU+GPU loading
)
model.eval()
print("Model loaded successfully!")

# 3. Test it with some prompts
test_prompts = [
    "Describe a formal social gathering.",
    "Express romantic tension between two characters.",
    "Write about a misunderstanding in polite society.",
    "Describe the countryside in spring."
]

print("\n" + "="*70)
print("INFERENCE RESULTS")
print("="*70)

for prompt in test_prompts:
    print(f"\n📝 Instruction: {prompt}")
    response = generate_response(model, tokenizer, prompt, max_length=200)
    print(f"💬 Response: {response}")
    print("-"*70)
2026-01-21 10:43:52.166397: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
E0000 00:00:1768992232.349079      24 cuda_dnn.cc:8579] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E0000 00:00:1768992232.400769      24 cuda_blas.cc:1407] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
W0000 00:00:1768992232.835837      24 computation_placer.cc:177] computation placer already registered. Please check linkage and avoid linking the same target more than once.
W0000 00:00:1768992232.835912      24 computation_placer.cc:177] computation placer already registered. Please check linkage and avoid linking the same target more than once.
W0000 00:00:1768992232.835916      24 computation_placer.cc:177] computation placer already registered. Please check linkage and avoid linking the same target more than once.
W0000 00:00:1768992232.835919      24 computation_placer.cc:177] computation placer already registered. Please check linkage and avoid linking the same target more than once.
CUDA available: True
GPU: Tesla P100-PCIE-16GB

======================================================================
Training with LORA technique
======================================================================

Loading base model...
Loading tokenizer from mistralai/Mistral-7B-v0.1...
Loading model from mistralai/Mistral-7B-v0.1...
`torch_dtype` is deprecated! Use `dtype` instead!
Enabling gradient checkpointing...
Applying LORA...
trainable params: 13,631,488 || all params: 7,255,363,584 || trainable%: 0.1879
Preparing dataset...
Loading 8 JSONL files...
  [1/8] Loaded 233 entries from /kaggle/input/jane-austen/emma.jsonl
  [2/8] Loaded 242 entries from /kaggle/input/jane-austen/pride_and_prejudice.jsonl
  [3/8] Loaded 245 entries from /kaggle/input/jane-austen/sense_and_sensibility.jsonl
  [4/8] Loaded 199 entries from /kaggle/input/jane-austen/lady_susan.jsonl
  [5/8] Loaded 194 entries from /kaggle/input/jane-austen/mansfield_park.jsonl
  [6/8] Loaded 197 entries from /kaggle/input/jane-austen/persuasion.jsonl
  [7/8] Loaded 221 entries from /kaggle/input/jane-austen/love_and_friendship.jsonl
  [8/8] Loaded 195 entries from /kaggle/input/jane-austen/northanger_abbey.jsonl
Total instruction-response pairs loaded: 1726
/tmp/ipykernel_24/1078592950.py:292: FutureWarning: `tokenizer` is deprecated and will be removed in version 5.0.0 for `Trainer.__init__`. Use `processing_class` instead.
  trainer = Trainer(
The model is already on multiple devices. Skipping the move to device specified in `args`.
The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'pad_token_id': 2}.
Starting training...
`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.
 [10/10 04:15, Epoch 0/1]
Step	Training Loss
10	6.380500
Caching is incompatible with gradient checkpointing in MistralDecoderLayer. Setting `past_key_values=None`.
Model saved to /kaggle/working/austen_models/lora_final
/usr/local/lib/python3.12/dist-packages/torch/utils/checkpoint.py:85: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(
LORA Response:
2003. The first of a major changes, and 21318. 17, and the time, 1865-based research and is that you can be the first of the next time to the end-old-d_00561416997312.

## What is a large.




-198.



-in, and 18.



I, but it’s what he had been taken by the second, the most important to the right and the number of the second one of the right time, a great job, 200.

======================================================================

All training complete!
Loading base model...
Loading tokenizer from mistralai/Mistral-7B-v0.1...
Loading model from mistralai/Mistral-7B-v0.1...
WARNING:accelerate.big_modeling:Some parameters are on the meta device because they were offloaded to the cpu.
Enabling gradient checkpointing...
---------------------------------------------------------------------------
HFValidationError                         Traceback (most recent call last)
/usr/local/lib/python3.12/dist-packages/peft/config.py in _get_peft_type(cls, model_id, **hf_hub_download_kwargs)
    261             try:
--> 262                 config_file = hf_hub_download(
    263                     model_id,

/usr/local/lib/python3.12/dist-packages/huggingface_hub/utils/_validators.py in _inner_fn(*args, **kwargs)
    105             if arg_name in ["repo_id", "from_id", "to_id"]:
--> 106                 validate_repo_id(arg_value)
    107 

/usr/local/lib/python3.12/dist-packages/huggingface_hub/utils/_validators.py in validate_repo_id(repo_id)
    153     if repo_id.count("/") > 1:
--> 154         raise HFValidationError(
    155             "Repo id must be in the form 'repo_name' or 'namespace/repo_name':"

HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/kaggle/working/austen_models/lora/checkpoint-70'. Use `repo_type` argument if needed.

During handling of the above exception, another exception occurred:

ValueError                                Traceback (most recent call last)
/tmp/ipykernel_24/1078592950.py in <cell line: 0>()
    464 base_model, tokenizer = load_model_and_tokenizer()
    465 
--> 466 model = PeftModel.from_pretrained(
    467     base_model,
    468     '/kaggle/working/austen_models/lora/checkpoint-70',

/usr/local/lib/python3.12/dist-packages/peft/peft_model.py in from_pretrained(cls, model, model_id, adapter_name, is_trainable, config, autocast_adapter_dtype, ephemeral_gpu_offload, low_cpu_mem_usage, key_mapping, **kwargs)
    438         if config is None:
    439             config = PEFT_TYPE_TO_CONFIG_MAPPING[
--> 440                 PeftConfig._get_peft_type(
    441                     model_id,
    442                     subfolder=kwargs.get("subfolder", None),

/usr/local/lib/python3.12/dist-packages/peft/config.py in _get_peft_type(cls, model_id, **hf_hub_download_kwargs)
    266                 )
    267             except Exception:
--> 268                 raise ValueError(f"Can't find '{CONFIG_NAME}' at '{model_id}'")
    269 
    270         loaded_attributes = cls.from_json_file(config_file)

ValueError: Can't find 'adapter_config.json' at '/kaggle/working/austen_models/lora/checkpoint-70'
# ============================================================================
# INFERENCE FROM SAVED CHECKPOINT
# ============================================================================

from peft import PeftModel
import torch

# 1. Load base model and tokenizer
print("Loading base model...")
base_model, tokenizer = load_model_and_tokenizer()

model = PeftModel.from_pretrained(
    base_model,
    '/kaggle/working/austen_models/lora_final',
    device_map="auto",              # automatically place layers on GPU/CPU
    offload_folder="/kaggle/working/offload",      # 🔴 REQUIRED
    torch_dtype=torch.float16,      # save memory
    low_cpu_mem_usage=True          # efficient CPU+GPU loading
)
model.eval()
print("Model loaded successfully!")

# 3. Test it with some prompts
test_prompts = [
    "Describe a formal social gathering.",
    "Express romantic tension between two characters.",
    "Write about a misunderstanding in polite society.",
    "Describe the countryside in spring."
]

print("\n" + "="*70)
print("INFERENCE RESULTS")
print("="*70)

for prompt in test_prompts:
    print(f"\n📝 Instruction: {prompt}")
    response = generate_response(model, tokenizer, prompt, max_length=200)
    print(f"💬 Response: {response}")
    print("-"*70)
from peft import PeftModel
import torch

# Load model
base_model, tokenizer = load_model_and_tokenizer()
model = PeftModel.from_pretrained(base_model, '/kaggle/working/austen_models/lora/checkpoint-100')
model.eval()

# Test
instruction = "Write a dialogue between two people at a ball."
response = generate_response(model, tokenizer, instruction, max_length=256)

print(f"Instruction: {instruction}")
print(f"\nResponse:\n{response}")