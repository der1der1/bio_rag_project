import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. 利用 32 核心 CPU 平行計算
NUM_THREADS = 16  # 設定 16-32 線程，避免核心過度競爭
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

# 2. 強制啟動 Hugging Face 離線模式
os.environ["HF_HUB_OFFLINE"] = "1"

MODEL_PATH = "./models/pubmedbert-base-embeddings"
DB_DIR = "./chroma_bio_db"

print(f"⚙️ 正在載入 PubMedBERT (啟用 {NUM_THREADS} 個 CPU 線程加速)...")
embedding_model = HuggingFaceEmbeddings(
    model_name=MODEL_PATH,
    model_kwargs={'device': 'cpu'}
)

print("載入 ChromaDB 向量庫...")
vector_db = Chroma(
    persist_directory=DB_DIR, 
    embedding_function=embedding_model
)

# 3. 測試檢索
query = "What is the mechanism of action for immune checkpoint inhibitors in NSCLC?"
print(f" 測試查詢: {query}")

results = vector_db.similarity_search(query, k=2)

print(f"\n 測試成功！找到 {len(results)} 筆相關文獻片段：")
for i, doc in enumerate(results, 1):
    print(f"[{i}] Title: {doc.metadata.get('title')}")
    print(f"    PMID: {doc.metadata.get('pmid')}")
    print(f"    Abstract: {doc.page_content[:150]}...\n")
