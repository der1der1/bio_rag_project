"""
說明:
  1. 載入本地 Llama-3-8B 基底模型與微調好的生醫 LoRA Adapter (PeftModel)。
  2. 整合第 4 週開發的 Advanced Retriever (Hybrid Search + BGE-Reranker) 進行多重檢索。
  3. 將檢索出的文獻 Context 與問題組合成 Alpaca Prompt 送入微調模型生成回答。
  4. 整理問題、檢索上下文 (Contexts)、模型回答 (Answer) 與標準答案 (Ground Truth)。
  5. 匯出為標準 JSON 格式，提供給 Ragas 評測套件計算 Faithfulness、Answer Relevance 等指標。
"""

import os
import json
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 引用先前寫好的進階檢索模組 (包含 Multi-Query + Hybrid Search + Cross-Encoder Reranker)
from advanced_retriever import advanced_search

# =====================================================================
# 1. 系統環境與 CPU 多執行緒運算優化
# =====================================================================
# 綁定 16 個 CPU 線程進行矩陣運算，避免多核心競爭帶來的效能下降
NUM_THREADS = 16
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

# 強制啟用 Hugging Face 離線模式，避免模型載入時嘗試連線遠端伺服器
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# =====================================================================
# 2. 載入本地基底模型 (Base Model) 與微調權重 (LoRA Adapter)
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 優先採用本地絕對路徑，若不存在則回退至模型 ID
LOCAL_MODEL_PATH = os.path.join(BASE_DIR, "models/Meta-Llama-3-8B-Instruct")
BASE_MODEL_ID = LOCAL_MODEL_PATH if os.path.exists(LOCAL_MODEL_PATH) else "meta-llama/Meta-Llama-3-8B-Instruct"

# 微調好的 LoRA Adapter 存放目錄
ADAPTER_PATH = os.path.join(BASE_DIR, "bio_llama3_adapter_v2")

print(f"正在載入 Tokenizer 與基底模型 ({BASE_MODEL_ID})...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, local_files_only=True)

# 載入 Float32 CPU 穩定的 Llama-3 基底模型
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, 
    torch_dtype=torch.float32, 
    device_map="cpu", 
    local_files_only=True
)

print(f"正在掛載微調後的生醫 LoRA Adapter ({ADAPTER_PATH})...")
# 將微調後的 Adapter 權重疊加至基底模型上
ft_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

# 切換模型至評估 (Inference) 模式，關閉 Dropout 等 Training 特有行為
ft_model.eval()

# =====================================================================
# 3. 定義測試問答組 (Ground Truth) 與 Prompt 樣板
# =====================================================================
# 測試案例：包含專業生醫問題與人工標註的標準答案 (Ground Truth)
test_cases = [
    {
        "question": "What is the primary mechanism of action for Pembrolizumab in NSCLC?",
        "ground_truth": "Pembrolizumab is a monoclonal antibody that targets the PD-1 receptor, blocking its interaction with PD-L1 and PD-L2 to restore T-cell anti-tumor immune response in NSCLC."
    },
    {
        "question": "What are common therapeutic targets for lung cancer immunotherapy?",
        "ground_truth": "Key targets include immune checkpoints such as PD-1, PD-L1, and CTLA-4, which help reactivate T-cells to attack lung cancer cells."
    }
]

# 初始化用於 Ragas 評測的資料結構 (標準 Ragas 欄位)
eval_data = {
    "question": [],      # 原始問題
    "contexts": [],      # RAG 檢索出的文獻片段列表 (List[str])
    "answer": [],        # 模型生成的回答
    "ground_truth": []   # 標準答案
}

# 沿用與微調階段相同的 Alpaca 格式 Prompt 樣板，確保模型指令跟隨能力最佳化
prompt_template = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are an expert biomedical assistant. Answer the medical question based on the provided literature context with precise PMID citations.

### Input (Context & Question):
Context: {}
Question: {}

### Response:
"""

# =====================================================================
# 4. 執行 End-to-End RAG 檢索、生成與評測數據收集
# =====================================================================
print("\n開始執行 End-to-End RAG 並蒐集評測數據...")

for item in test_cases:
    q = item["question"]
    gt = item["ground_truth"]

    try:
        # Step A: 呼叫 Advanced Search 進行檢索 (混合檢索 + Reranker 重排序)
        retrieved_docs = advanced_search(q, top_n=3)
        
        # 提取檢索到的文獻純文字內容
        contexts_text = [doc.page_content for doc in retrieved_docs]
        if not contexts_text:
            print(f"警告：問題「{q}」沒有檢索到任何相關文獻")
            
        # 將多篇文獻拼接為單一 Context 字串
        context_str = " ".join(contexts_text)

        # Step B: 組合輸入文本並進行 Tokenization
        input_text = prompt_template.format(context_str, q)
        inputs = tokenizer(
            input_text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=1024
        ).to("cpu")

        # Step C: 使用微調模型進行推論生成 (關閉梯度計算以節省 CPU 記憶體)
        with torch.no_grad():
            outputs = ft_model.generate(
                **inputs, 
                max_new_tokens=150, 
                temperature=0.1,         # 低 Temperature 確保醫學回答的穩定度
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            
        # 截取模型新生成的回答部分 (排除掉前面的 Prompt 轉譯)
        answer = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        ).strip()

    except Exception as e:
        print(f"問題「{q}」執行失敗，錯誤訊息：{e}")
        answer = ""
        contexts_text = []

    # 收集結果至 Ragas 欄位中
    eval_data["question"].append(q)
    eval_data["contexts"].append(contexts_text)
    eval_data["answer"].append(answer)
    eval_data["ground_truth"].append(gt)

# =====================================================================
# 5. 匯出評測資料集為 JSON 檔案
# =====================================================================
output_json_path = "eval_results_input.json"
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(eval_data, f, ensure_ascii=False, indent=2)

print(f"\n評測資料集建立完成，已成功儲存至 '{output_json_path}'！")