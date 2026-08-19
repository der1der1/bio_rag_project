import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# =====================================================================
# 1. 綁定 32 核 CPU 多執行緒平行運算
# =====================================================================
NUM_THREADS = 16
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

# 設定路徑
BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"  # 或是你本地的基底模型路徑
ADAPTER_PATH = "./bio_llama3_adapter"

print("[1/3] 正在載入 Base Llama-3-8B 基底模型與 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# 載入原始基底模型 (Base Model)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float32,
    device_map="cpu"
)

# 測試用醫學上下文與問題
test_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are an expert biomedical assistant. Answer the medical question based on the provided literature context with precise PMID citations.

### Input (Context & Question):
Context: Pembrolizumab (PMID: 32154321) is a humanized monoclonal antibody used in cancer immunotherapy. It targets the PD-1 receptor and prevents binding with PD-L1, resulting in activation of T-cell-mediated immune response against NSCLC tumors.
Question: What is the primary target and mechanism of action for FOLFIRINOX in pancreatic cancer?

### Response:
"""
inputs = tokenizer(test_prompt, return_tensors="pt").to("cpu")
# What is the primary target and mechanism of action for Pembrolizumab in NSCLC?

# =====================================================================
# 2. 測試：微調前的原始基底模型 (Base Model) 回答
# =====================================================================
print("\n正在生成 [微調前] 原始 Llama-3-8B 的回答...")
with torch.no_grad():
    outputs_base = base_model.generate(
        **inputs, 
        max_new_tokens=150, 
        temperature=0.1,
        do_sample=False
    )
response_base = tokenizer.decode(outputs_base[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

# =====================================================================
# 3. 掛載微調後的 QLoRA Adapter 並測試回答
# =====================================================================
print("\n[2/3] 正在動態掛載 QLoRA Adapter 權重 (Bio-Llama-3-Adapter)...")
finetuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("\n正在生成 [微調後] Bio-Llama-3-FT 的回答...")
with torch.no_grad():
    outputs_ft = finetuned_model.generate(
        **inputs, 
        max_new_tokens=150, 
        temperature=0.1,
        do_sample=False
    )
response_ft = tokenizer.decode(outputs_ft[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

# =====================================================================
# 4. 印出對比結果
# =====================================================================
print("\n" + "="*30 + " 對比實驗結果 " + "="*30)
print("\n【微調前 - 原始 Llama-3-8B 回答】:")
print(response_base.strip())

print("\n【微調後 - Bio-Llama-3-FT 回答】:")
print(response_ft.strip())
print("\n" + "="*74)