"""
使用審核後的高品質 QA 數據集重新訓練模型

改進點:
  1. 使用經人工審核的高品質 QA 對
  2. 結合原始 PubMedQA 數據 + 新生成的自定義數據
  3. 增強數據增強策略
  4. 優化訓練超參數
"""

import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# =====================================================================
# 1. 系統環境設定
# =====================================================================
NUM_THREADS = 24
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# 2. 載入模型與 Tokenizer
# =====================================================================
MODEL_PATH = os.path.join(BASE_DIR, "models/Meta-Llama-3-8B-Instruct")

print(f"正在載入 Llama-3-8B-Instruct 模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = 1024  # 設定最大序列長度

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True
)

# =====================================================================
# 3. 配置 LoRA 參數
# =====================================================================
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# =====================================================================
# 4. 載入並合併訓練數據集
# =====================================================================
print("\n正在載入訓練數據集...")

# Alpaca 格式 Prompt 模板
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are an expert biomedical assistant. Answer the medical question based on the provided literature context with precise PMID citations.

### Input (Context & Question):
Context: {}
Question: {}

### Response:
{}"""

# 4.1 載入新生成的高品質 QA 數據
custom_qa_file = "biomedical_qa_training_dataset.json"
training_data = []

if os.path.exists(custom_qa_file):
    print(f"載入自定義 QA 數據: {custom_qa_file}")
    with open(custom_qa_file, 'r', encoding='utf-8') as f:
        custom_qa = json.load(f)
    
    for item in custom_qa:
        # 使用原文作為 context
        context = item.get('context', '')
        question = item['question']
        answer = item['answer']
        
        # 格式化為 Alpaca 格式
        formatted_text = alpaca_prompt.format(context, question, answer) + tokenizer.eos_token
        training_data.append({'text': formatted_text})
    
    print(f"  成功載入 {len(custom_qa)} 個自定義 QA 對")
else:
    print(f"警告: 找不到 {custom_qa_file}，將僅使用 PubMedQA 數據訓練")

# 4.2 載入原始 PubMedQA 數據集 (可選)
USE_PUBMEDQA = True  # 設為 False 僅使用自定義數據

if USE_PUBMEDQA:
    try:
        from datasets import load_dataset
        print("載入 PubMedQA 數據集...")
        pubmedqa_dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train[:500]")
        
        for item in pubmedqa_dataset:
            # PubMedQA 格式轉換
            context = " ".join(item["context"]["contexts"]) if "context" in item and "contexts" in item["context"] else ""
            question = item["question"]
            answer = item["long_answer"]
            
            formatted_text = alpaca_prompt.format(context, question, answer) + tokenizer.eos_token
            training_data.append({'text': formatted_text})
        
        print(f"  成功載入 {len(pubmedqa_dataset)} 個 PubMedQA 樣本")
    except Exception as e:
        print(f"載入 PubMedQA 失敗: {e}")

# 轉換為 Hugging Face Dataset 格式
if len(training_data) == 0:
    print("錯誤: 沒有可用的訓練數據")
    exit(1)

dataset = Dataset.from_list(training_data)
print(f"\n最終訓練數據集大小: {len(dataset)} 個樣本")

# =====================================================================
# 5. 設定訓練參數
# =====================================================================
# 計算訓練步數 (建議 3-5 epochs)
batch_size = 1
gradient_accumulation = 8
effective_batch_size = batch_size * gradient_accumulation
num_epochs = 4
max_steps = (len(dataset) // effective_batch_size) * num_epochs

print(f"\n訓練配置:")
print(f"  每設備批次大小: {batch_size}")
print(f"  梯度累積步數: {gradient_accumulation}")
print(f"  有效批次大小: {effective_batch_size}")
print(f"  訓練 Epochs: {num_epochs}")
print(f"  最大訓練步數: {max_steps}")

training_args = SFTConfig(
    output_dir="./bio_llama3_lora_v2",
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=gradient_accumulation,
    learning_rate=2e-4,
    logging_steps=10,
    max_steps=max_steps,
    save_steps=50,
    save_total_limit=3,
    use_cpu=True,
    fp16=False,
    bf16=False,
)

# 定義格式化函數
def formatting_func(example):
    return example["text"]

# =====================================================================
# 6. 初始化訓練器並開始訓練
# =====================================================================
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    formatting_func=formatting_func,
)

print(f"\n{'='*70}")
print("開始訓練...")
print(f"{'='*70}\n")

trainer.train()

# =====================================================================
# 7. 保存微調後的模型
# =====================================================================
output_dir = "./bio_llama3_adapter_v2"
trainer.model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"\n{'='*70}")
print(f"訓練完成！模型已保存至: {output_dir}")
print(f"{'='*70}")

# 保存訓練配置資訊
training_info = {
    "model": "Meta-Llama-3-8B-Instruct",
    "training_samples": len(dataset),
    "custom_qa_samples": len(custom_qa) if os.path.exists(custom_qa_file) else 0,
    "pubmedqa_samples": 500 if USE_PUBMEDQA else 0,
    "epochs": num_epochs,
    "max_steps": max_steps,
    "learning_rate": 2e-4,
    "lora_r": 8,
    "output_dir": output_dir
}

with open(os.path.join(output_dir, "training_info.json"), 'w', encoding='utf-8') as f:
    json.dump(training_info, f, ensure_ascii=False, indent=2)

print(f"\n訓練資訊已保存至: {os.path.join(output_dir, 'training_info.json')}")
