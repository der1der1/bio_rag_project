import os
import json
import torch
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# 綁定 32 核 CPU 平行加速
NUM_THREADS = 16
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)

print(" 載入生醫專用 PubMedBERT 評測 Embedding 模型...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_PATH = os.path.join(BASE_DIR, "models/pubmedbert-base-embeddings")

eval_model = SentenceTransformer(EMBEDDING_PATH, device="cpu")

# 1. 讀取上一步產生的評測 JSON 檔
with open("eval_results_input.json", "r", encoding="utf-8") as f:
    data = json.load(f)

questions = data["question"]
contexts_list = data["contexts"]
answers = data["answer"]
ground_truths = data["ground_truth"]

results = []

print("開始進行本機學術級 RAG Triad 指標量化計算...")

for i in range(len(questions)):
    q = questions[i]
    ans = answers[i]
    gt = ground_truths[i]
    ctx_text = " ".join(contexts_list[i])
    
    # 計算向量 Embeddings
    q_emb = eval_model.encode(q, convert_to_tensor=True)
    ans_emb = eval_model.encode(ans, convert_to_tensor=True)
    gt_emb = eval_model.encode(gt, convert_to_tensor=True)
    ctx_emb = eval_model.encode(ctx_text, convert_to_tensor=True)
    
    # 指標 1: Context Precision (檢索出來的內文與問題/標準答案的語意相似度)
    ctx_precision = float(util.cos_sim(q_emb, ctx_emb)[0][0])
    
    # 指標 2: Faithfulness (回答是否來自檢索內文 - 計算 Answer 與 Context 的相似度)
    faithfulness = float(util.cos_sim(ans_emb, ctx_emb)[0][0])
    
    # 指標 3: Answer Relevance / Quality (回答與標準答案 Ground Truth 的相似度)
    answer_relevance = float(util.cos_sim(ans_emb, gt_emb)[0][0])
    
    results.append({
        "Question": q,
        "Context Precision": round(ctx_precision, 4),
        "Faithfulness": round(faithfulness, 4),
        "Answer Relevance": round(answer_relevance, 4)
    })

# 轉為 DataFrame 呈現
df = pd.DataFrame(results)

print("\n" + "="*30 + " 本機學術量化評測結果 " + "="*30)
print(df.to_string(index=False))

print("\n【RAG Triad 平均得分】:")
print(f" - Context Precision (檢索精準度): {df['Context Precision'].mean():.4f}")
print(f" - Faithfulness      (零幻覺忠實度): {df['Faithfulness'].mean():.4f}")
print(f" - Answer Relevance  (回答相關度)  : {df['Answer Relevance'].mean():.4f}")
print("="*75)

# 存成 CSV 報告
df.to_csv("local_evaluation_report.csv", index=False)
print("完整評測數據報告已匯出至 local_evaluation_report.csv")