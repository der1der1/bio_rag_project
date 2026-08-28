"""
功能說明:
  1. 從現有 ChromaDB 向量資料庫中提取已載入的 500 份 PubMed 文獻
  2. 使用本地 Llama-3 模型自動生成「問題-答案」配對 (QA Pairs)
  3. 針對每篇文獻生成多種類型的問題 (事實型、推理型、臨床應用型)
  4. 輸出高品質訓練數據集 JSON 格式，供後續模型微調使用
  
改進策略:
  - 多樣化問題類型：包含定義、機制、臨床應用、比較分析等
  - 確保答案來源可追溯：每個答案都基於原文獻內容
  - 品質控制：過濾過短或低品質的生成結果
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from tqdm import tqdm

# =====================================================================
# 1. 系統環境設定
# =====================================================================
NUM_THREADS = 16
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# 2. 載入向量資料庫與 Embedding 模型
# =====================================================================
print("正在載入 ChromaDB 向量資料庫...")
EMBED_MODEL_PATH = os.path.join(BASE_DIR, "models/pubmedbert-base-embeddings")
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_bio_db")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL_PATH,
    model_kwargs={"device": "cpu"}
)

vectorstore = Chroma(
    persist_directory=CHROMA_DB_PATH,
    embedding_function=embeddings
)

# =====================================================================
# 3. 載入本地 Llama-3 模型用於生成問題與答案
# =====================================================================
print("正在載入 Llama-3 模型...")
MODEL_PATH = os.path.join(BASE_DIR, "models/Meta-Llama-3-8B-Instruct")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True
)
model.eval()
# =====================================================================
# 4. 定義問題生成的 Prompt 模板
# =====================================================================
QUESTION_GEN_TEMPLATE = """You are a biomedical expert. Based on the scientific text below, generate exactly 3 specific, factual question-answer pairs about the biomedical content.

Text:
{context}

Generate ONLY valid JSON in this exact format (no extra text before or after):
{{
  "qa_pairs": [
    {{"question": "specific factual question about mechanisms, drugs, or targets", "answer": "precise answer with technical details"}},
    {{"question": "specific factual question about therapeutic approaches or clinical applications", "answer": "precise answer with technical details"}},
    {{"question": "specific factual question about biomarkers, methods, or outcomes", "answer": "precise answer with technical details"}}
  ]
}}

Requirements:
- Output ONLY the JSON object, nothing else
- Questions must ask about SPECIFIC mechanisms, drugs, targets, methods, biomarkers, or clinical details mentioned in the text
- Answers must be factual, precise, and at least 30 words
- Use technical terminology from the text (e.g., protein names, drug names, cell types, mechanisms)
- DO NOT ask generic questions like "What is the main focus" or "What are the implications"
- Examples of good questions:
  * "What is the mechanism of action for [specific drug/protein]?"
  * "What are the key therapeutic targets for [specific disease/condition]?"
  * "What biomarkers are used to detect [specific condition]?"
  * "How does [specific method/technology] improve [specific outcome]?"

JSON:"""

# =====================================================================
# 5. LLM 生成函數
# =====================================================================
def generate_text(prompt, max_tokens=1000):
    """使用 Llama-3 生成文本"""
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=2048
    ).to("cpu")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.4,  # 稍微提高溫度以產生更多樣化的問題
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,  # 提高懲罰以避免重複的問題模式
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], 
        skip_special_tokens=True
    ).strip()
    
    return response

# =====================================================================
# 6. 從文獻生成 QA 對
# =====================================================================
def clean_and_extract_json(response):
    """清理並提取有效的 JSON 內容"""
    # 移除 Markdown 程式碼區塊
    if "```json" in response:
        response = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        response = response.split("```")[1].split("```")[0].strip()
    
    # 移除前後的多餘文字，只保留 JSON 部分
    # 找到第一個 {
    start_idx = response.find('{')
    if start_idx == -1:
        return None
    
    # 從後往前找最後一個完整的 }
    # 先找到所有可能的 } 位置
    end_idx = -1
    for i in range(len(response) - 1, start_idx, -1):
        if response[i] == '}':
            # 嘗試解析到這個位置的 JSON
            try:
                test_json = response[start_idx:i+1]
                json.loads(test_json)
                end_idx = i + 1
                break
            except:
                continue
    
    if end_idx == -1:
        return None
    
    return response[start_idx:end_idx]

def generate_qa_from_document(doc_content, doc_metadata):
    """從單一文獻生成多個 QA 對"""
    
    # 限制文獻長度避免 Token 超限，但保留更多內容以提取具體細節
    truncated_content = doc_content[:2000] if len(doc_content) > 2000 else doc_content
    
    prompt = QUESTION_GEN_TEMPLATE.format(context=truncated_content)
    
    max_retries = 3  # 增加重試次數
    for attempt in range(max_retries):
        try:
            response = generate_text(prompt, max_tokens=1200)
            
            # 清理並提取 JSON
            cleaned_response = clean_and_extract_json(response)
            
            if cleaned_response is None:
                if attempt < max_retries - 1:
                    print(f"\n第 {attempt + 1} 次嘗試失敗，重試中...")
                    continue
                else:
                    print(f"\nJSON 提取失敗（已重試 {max_retries} 次）")
                    print(f"原始輸出前 500 字: {response[:500]}")
                    return []
            
            # 解析 JSON
            qa_data = json.loads(cleaned_response)
            
            # 驗證格式
            if "qa_pairs" in qa_data and isinstance(qa_data["qa_pairs"], list):
                valid_pairs = []
                for pair in qa_data["qa_pairs"]:
                    if (isinstance(pair, dict) and 
                        "question" in pair and 
                        "answer" in pair and
                        len(pair["question"]) > 15 and  # 稍微提高問題長度要求
                        len(pair["answer"]) > 30 and    # 降低答案長度要求以適應更精確的答案
                        "?" in pair["question"]):       # 確保是問題格式
                        
                        # 添加文獻來源資訊
                        pair["source"] = doc_metadata.get("source", "unknown")
                        pair["context"] = truncated_content[:800]  # 保留更多上下文
                        valid_pairs.append(pair)
                
                if valid_pairs:
                    return valid_pairs
                else:
                    if attempt < max_retries - 1:
                        print(f"\n生成的 QA 對不符合品質要求，重試中...")
                        continue
            else:
                if attempt < max_retries - 1:
                    print(f"\nJSON 格式不正確，重試中...")
                    continue
            
        except json.JSONDecodeError as e:
            if attempt < max_retries - 1:
                print(f"\nJSON 解析失敗: {e}，重試中...")
                continue
            else:
                print(f"\nJSON 解析失敗（已重試 {max_retries} 次）: {e}")
                if cleaned_response:
                    print(f"清理後的輸出前 500 字: {cleaned_response[:500]}")
        except Exception as e:
            print(f"\n生成 QA 時發生錯誤: {e}")
            if attempt < max_retries - 1:
                continue
    
    return []

# =====================================================================
# 7. 批量處理所有文獻
# =====================================================================
def extract_all_documents():
    """從 ChromaDB 提取所有文獻"""
    try:
        # 獲取所有文檔
        collection = vectorstore._collection
        all_data = collection.get()
        
        documents = []
        for i in range(len(all_data['ids'])):
            doc = {
                'content': all_data['documents'][i],
                'metadata': all_data['metadatas'][i] if all_data['metadatas'] else {}
            }
            documents.append(doc)
        
        return documents
    except Exception as e:
        print(f"提取文獻時發生錯誤: {e}")
        return []

# =====================================================================
# 8. 主執行流程
# =====================================================================
def main():
    print("開始從向量資料庫提取文獻...")
    documents = extract_all_documents()
    print(f"成功提取 {len(documents)} 篇文獻")
    
    if len(documents) == 0:
        print("錯誤：未能從向量資料庫提取任何文獻")
        return
    
    all_qa_pairs = []
    failed_count = 0
    
    print(f"\n開始生成 QA 對 (預計處理 {len(documents)} 篇文獻)...")
    
    # 測試模式：先處理前 10 篇以驗證效果 (註解下一行以處理全部)
    documents = documents[:10]  # 測試模式
    print(f"【測試模式】僅處理前 {len(documents)} 篇文獻")
    
    for idx, doc in enumerate(tqdm(documents, desc="生成 QA 對")):
        qa_pairs = generate_qa_from_document(doc['content'], doc['metadata'])
        
        if qa_pairs:
            all_qa_pairs.extend(qa_pairs)
            # 顯示第一個成功的例子
            if len(all_qa_pairs) == len(qa_pairs):  # 第一次成功
                print(f"\n✓ 首個成功範例:")
                print(f"  Q: {qa_pairs[0]['question'][:80]}...")
                print(f"  A: {qa_pairs[0]['answer'][:80]}...")
        else:
            failed_count += 1
        
        # 每處理 20 篇文獻保存一次中間結果
        if (idx + 1) % 20 == 0:
            interim_path = f"qa_dataset_interim_{idx+1}.json"
            with open(interim_path, "w", encoding="utf-8") as f:
                json.dump(all_qa_pairs, f, ensure_ascii=False, indent=2)
            print(f"\n中間結果已保存至 {interim_path}")
    
    # =====================================================================
    # 9. 輸出最終數據集
    # =====================================================================
    output_file = "biomedical_qa_training_dataset.json"
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_qa_pairs, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"QA 數據集生成完成！")
    print(f"總文獻數: {len(documents)}")
    print(f"成功生成 QA 對: {len(all_qa_pairs)}")
    print(f"失敗數量: {failed_count}")
    print(f"平均每篇文獻生成: {len(all_qa_pairs)/max(len(documents)-failed_count, 1):.2f} 個 QA 對")
    print(f"輸出檔案: {output_file}")
    print(f"{'='*60}")
    
    # 輸出品質統計
    if all_qa_pairs:
        avg_q_len = sum(len(qa['question']) for qa in all_qa_pairs) / len(all_qa_pairs)
        avg_a_len = sum(len(qa['answer']) for qa in all_qa_pairs) / len(all_qa_pairs)
        print(f"\n品質統計:")
        print(f"  平均問題長度: {avg_q_len:.1f} 字元")
        print(f"  平均答案長度: {avg_a_len:.1f} 字元")
        
        # 顯示前 3 個範例
        print(f"\n前 3 個 QA 範例:")
        for i, qa in enumerate(all_qa_pairs[:3], 1):
            print(f"\n[範例 {i}]")
            print(f"Q: {qa['question']}")
            print(f"A: {qa['answer'][:150]}...")

if __name__ == "__main__":
    main()
