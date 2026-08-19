import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# =====================================================================
# 1. 綁定 32 核心 CPU 平行加速與強制離線模式
# =====================================================================
NUM_THREADS = 24  # 分配 24 個線程進行訓練矩陣計算
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

# 啟動離線模式，避免讀取本地檔案時仍嘗試與線上 Hub 連線
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# 2. 載入本地模型與 Tokenizer
# =====================================================================
# 指向剛才下載完成的本地模型權重目錄
MODEL_PATH = os.path.join(BASE_DIR, "models/Meta-Llama-3-8B-Instruct")

print(f"正在從本地資料夾載入 Llama-3-8B-Instruct 模型至 CPU:")
print(f"路徑: {MODEL_PATH}")
print(f"(啟用 {NUM_THREADS} 多線程平行計算)...")

# local_files_only=True 確保完全讀取本地資料夾
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# 在 CPU 上載入 Float32 模型（穩定且相容性最好）
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True
)

# =====================================================================
# 3. 配置 LoRA 參數 (只微調約 1% 的關鍵參數以降低 CPU 負擔)
# =====================================================================
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                       # 低 Rank 設定以加速 CPU 運算
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()  # 印出可訓練參數比例

# =====================================================================
# 4. 準備生醫微調數據集 (PubMedQA)
# =====================================================================
print("載入 PubMedQA 微調數據集...")
# 使用相容新版 datasets 的標準 Parquet 格式數據集
dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train[:500]") # 先取 500 筆測試
# dataset = load_dataset("bigbio/pubmed_qa", "pubmed_qa_labeled_fold0_source", split="train[:500]")  # 先取 500 筆測試
# dataset = load_dataset("pubmed_qa", "pqa_labeled", split="train[:500]") # 先取 500 筆測試

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are an expert biomedical assistant. Answer the medical question based on the provided literature context with precise PMID citations.

### Input (Context & Question):
Context: {}
Question: {}

### Response:
{}"""

def format_prompts(examples):
    contexts = [" ".join(c["contexts"]) for c in examples["context"]]
    questions = examples["question"]
    answers   = examples["long_answer"]
    texts = [alpaca_prompt.format(c, q, a) + tokenizer.eos_token for c, q, a in zip(contexts, questions, answers)]
    return { "text" : texts }

formatted_dataset = dataset.map(format_prompts, batched=True)

# =====================================================================
# 5. 設定 CPU 訓練參數並開始訓練
# =====================================================================
training_args = SFTConfig(
    output_dir="./bio_llama3_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    logging_steps=5,
    max_steps=189,               # CPU 訓練 30 步約需 1~2 小時。每八筆資料更新一次參數500筆資料 / 8 = 63 次，每63次更新才夠跑完一組500筆資料，此一63次又稱做一個epoch，小資料訓練大約是3~5 epoch因此測試4個 epoch，也就是設定500/8 * 3 =189 steps (四小時)
    use_cpu=True,               # 強制指定使用 CPU
    fp16=False,
    bf16=False,
    dataset_text_field="text",
    max_length=1024,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_dataset,
    processing_class=tokenizer,
    args=training_args,
)

print("\n開始在 32 核 CPU 上執行 QLoRA / LoRA 微調...")
print("提示：微調過程中可隨時按 Ctrl+C 中斷，進度會被記錄。")
trainer.train()

# 儲存微調後的 Adapter 權重
output_adapter_dir = os.path.join(BASE_DIR, "bio_llama3_adapter")
model.save_pretrained(output_adapter_dir)
tokenizer.save_pretrained(output_adapter_dir)
print(f"\n微調完成！LoRA Adapter 權重已成功儲存至: {output_adapter_dir}")