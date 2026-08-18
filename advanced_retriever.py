# =====================================================================
# 【程式總結】這是一套進階的「生醫文獻 AI 搜尋引擎 (RAG)」
# 運作原理：
# 1. 把你的問題自動換句話說、補充同義詞（Multi-Query）
# 2. 同時搜尋「概念相似」與「字面相同」的資料（混合檢索 Hybrid Search）
# 3. 請一位嚴格的 AI 評審對篩選出來的文章進行深度打分（重排序 Reranker）
# =====================================================================

import os
import torch
from typing import List
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

# =====================================================================
# 1. 系統硬體效能與資料庫初始化設定
# =====================================================================

# 用 16 個 CPU 核心同時運算，加快處理速度
NUM_THREADS = 16  
torch.set_num_threads(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

# 設定「離線模式」，強制電腦只讀取本機已經下載好的 AI 模型，不要上網下載
os.environ["HF_HUB_OFFLINE"] = "1"

# 自動取得目前程式檔案所在的資料夾路徑，方便找尋相關資料夾
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 定義各種模型與資料庫存放的資料夾位置
EMBEDDING_PATH = os.path.join(BASE_DIR, "models/pubmedbert-base-embeddings")  # 文字轉向量模型 (理解語意用)
RERANKER_PATH = os.path.join(BASE_DIR, "models/bge-reranker-large")            # 深度比對模型 (精準打分用)
DB_DIR = os.path.join(BASE_DIR, "chroma_bio_db")                                # 存放醫學文獻的向量資料庫

print("正在載入 PubMedBERT Embedding 與 ChromaDB...")

# 載入「語意翻譯 (Embedding)」：把文字轉換成電腦的「數字向量」
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_PATH,
    model_kwargs={'device': 'cpu'} # 指定使用 CPU 來進行計算
)

# 連接向量資料庫 (ChromaDB)：存放所有已經轉換成向量的醫學文獻
vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_model)

# ---------------------------------------------------------------------
# 建立傳統的「關鍵字搜尋器 (BM25 Retriever)」
# 目的：向量搜尋擅長找「概念」，但有時會漏掉專有名詞。BM25 擅長找「精準字詞 match」
# ---------------------------------------------------------------------
raw_db_data = vector_db.get() # 從資料庫撈出所有的原始文章內容與備註資訊

# 把撈出來的資料重新打包成 LangChain 格式的文獻物件 (Document)
all_docs = [
    Document(page_content=text, metadata=meta)
    for text, meta in zip(raw_db_data["documents"], raw_db_data["metadatas"])
]

# 初始化 BM25 關鍵字搜尋引擎，設定它每次搜尋最多先找出 15 篇最相關的文章
bm25_retriever = BM25Retriever.from_documents(all_docs)
bm25_retriever.k = 15

print("載入 BGE-Reranker-Large (Cross-Encoder Model)...")
# 載入「終極評審 (Reranker Model)」：
# 它會把「使用者問題」和「搜尋到的文章」疊在一起做極度的細節比對，精準度最高但比較耗時
reranker = CrossEncoder(RERANKER_PATH, max_length=512, device='cpu')


# =====================================================================
# 2. 自動補充關鍵字邏輯 (Multi-Query / 語意擴充)
#    比喻：使用者只搜「胃痛」，系統自動補上「胃潰瘍、胃食道逆流」一起搜
# =====================================================================
def generate_multi_queries(original_query: str) -> List[str]:
    """
    輸入：使用者的原始問題 (字串)
    輸出：包含補充同義詞後的多次搜尋問題清單 (清單)
    """
    queries = [original_query] # 預設第一組問題就是原問題
    
    # 建置一個字典：當發現特定醫學縮寫時，自動展開成完整的專有名詞
    synonyms_map = {
        "NSCLC": "non-small cell lung cancer",                                      # 非小細胞肺癌
        "PD-1": "programmed cell death protein 1 inhibitor pembrolizumab nivolumab", # 免疫檢查點抑制劑
        "immunotherapy": "immune checkpoint blockade therapy",                     # 免疫療法
        "EGFR": "epidermal growth factor receptor mutation"                        # EGFR 基因突變
    }
    
    expanded_query = original_query
    # 逐一檢查問題裡有沒有包含上述的縮寫，有的話就把完整名稱加在後面
    for key, val in synonyms_map.items():
        if key.lower() in original_query.lower():
            expanded_query += f" {val}"
            
    # 如果有擴充成功，就把這一組加了完整名詞的新問題也納入搜尋清單中
    if expanded_query != original_query:
        queries.append(expanded_query)
        
    return queries


# =====================================================================
# 3. AI 評審深度打分與重新排序邏輯 (Reranking)
#    比喻：從初選拿到的 20 篇文章中，一篇一篇細讀，選出前 3 名最精準的
# =====================================================================
def rerank_documents(query: str, candidate_docs: List[Document], top_n: int = 3) -> List[Document]:
    """
    輸入：原始問題、初選出來的候選文章清單、最終要挑選幾篇(預設3篇)
    輸出：分數最高且重新排好序的前 N 篇文章
    """
    # 如果初選根本沒找到任何文章，直接傳回空結果
    if not candidate_docs:
        return []
    
    # 把「問題」和「文章內容」配對成組：[[問題, 文章A], [問題, 文章B], ...]
    pairs = [[query, doc.page_content] for doc in candidate_docs]
    
    # 讓 Reranker 模型為每一對 [問題+文章] 計算相關度分數 (分數越高越相關)
    scores = reranker.predict(pairs, batch_size=16)
    
    # 將文章和對應的分數綁定在一起，並依照分數由高到低（ reverse=True ）排序
    doc_score_pairs = list(zip(candidate_docs, scores))
    sorted_pairs = sorted(doc_score_pairs, key=lambda x: x[1], reverse=True)
    
    # 只取前 top_n 篇 (例如前 3 篇)，並把分數記錄在文章的詳細資訊 (metadata) 中
    final_docs = []
    for doc, score in sorted_pairs[:top_n]:
        doc.metadata["rerank_score"] = float(score) # 記錄分數供後續參考
        final_docs.append(doc)
        
    return final_docs


# =====================================================================
# 4. 檢索主流程 (Advanced Search API)
#    將前面的「同義詞擴充」->「混合檢索」->「AI評審打分」串聯起來
# =====================================================================
def advanced_search(query: str, top_n: int = 3) -> List[Document]:
    print(f"\n [1. 收到原始查詢]: '{query}'")
    
    # 第一步：擴充問題 (Multi-Query)
    queries = generate_multi_queries(query)
    print(f" [Multi-Query 擴充結果]: {queries}")
    
    candidate_docs_dict = {} # 用來存放初選文章的口袋名單（用字典避免重複收錄同一篇）
    
    # 第二步：雙軌搜尋 (Hybrid Search = 語意相似度 + 字面關鍵字)
    for q in queries:
        # A 軌：向量搜尋 (Dense Search) - 找概念相似的前 10 篇
        dense_res = vector_db.similarity_search(q, k=10)
        
        # B 軌：關鍵字搜尋 (Sparse / BM25 Search) - 找字詞完全比對到的文章
        sparse_res = bm25_retriever.invoke(q)

        # 把 A 軌和 B 軌找到的文章合併，並透過 PMID (文章唯一編號) 來排除重複的文章
        for doc in dense_res + sparse_res:
            pmid = doc.metadata.get("pmid", doc.page_content[:50]) # 拿 PMID 當唯一 Key
            if pmid not in candidate_docs_dict:
                candidate_docs_dict[pmid] = doc
                
    # 將去重後的文章轉成清單，這就是我們的「海選候選池」
    candidates = list(candidate_docs_dict.values())
    print(f" [2. 候選池 (Candidate Pool) 建立完成]: 收集到 {len(candidates)} 筆不重複文獻")
    
    # 第三步：終極重排序 (Reranking)
    print(f" [3. BGE-Reranker 重排序中] (計算 CPU Cross-Attention 分數)...")
    final_ranked_docs = rerank_documents(query, candidates, top_n=top_n)
    
    return final_ranked_docs


# =====================================================================
# 5. 實際測試程式 (測試這個搜尋引擎好不好用)
#    只會在直接執行此檔案時運作，被別的程式引用時不會被執行
# =====================================================================
if __name__ == "__main__":
    # 設定一個測試問題：非小細胞肺癌 (NSCLC) 對 PD-1 抑制劑的治療反應如何？
    test_query = "What are the therapeutic responses to PD-1 blockades in NSCLC?"
    
    # 執行進階搜尋，希望能拿到前 3 篇最佳論文
    results = advanced_search(test_query, top_n=3)
    
    # 將搜尋結果印在螢幕上給使用者看
    print("\n --- 最終 Advanced RAG (Multi-Query + Hybrid + Reranker) 檢索結果 ---")
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] 論文標題: {doc.metadata.get('title')}")
        print(f"    PMID: {doc.metadata.get('pmid')} | 來源: {doc.metadata.get('source')}")
        print(f"    BGE-Reranker 相關度得分: {doc.metadata.get('rerank_score'):.4f}")
        print(f"    內文摘要: {doc.page_content[:150]}...")