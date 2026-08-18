import os
import torch

from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# 引用先前寫好的 advanced_retriever 模組
from advanced_retriever import advanced_search


# =====================================================================
# 1. 初始化本地 Ollama LLM (Llama-3-8B)
# =====================================================================
print("連線至本地 CPU 加速 Ollama 服務...")
llm = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama3:8b", # 剛剛下載的很猛的模型
    temperature=0.2
)

# =====================================================================
# 2. 設計帶有 Citation (PMID 引用) 的醫學 Prompt 範本
# =====================================================================
prompt_template = """
You are a top-tier biomedical AI assistant. Analyze the provided PubMed literature snippets carefully and answer the question.

[Context Literature]:
{context}

[User Question]:
{question}

[Requirements]:
1. Direct Answer: Provide a concise and accurate scientific answer.
2. Evidence & Citations: You MUST cite the corresponding [PMID: xxx] for every clinical claim or finding.
3. Zero Hallucination: Base your response ONLY on the provided context.

[Biomedical Answer]:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# =====================================================================
# 3. 生醫 RAG 管道 (Pipeline) 主邏輯
# =====================================================================
def ask_biomedical_rag(query: str):
    # Step 1: 執行 Advanced RAG (Multi-Query + Hybrid + BGE-Reranker) 抓取 Top 3 文獻
    retrieved_docs = advanced_search(query, top_n=3)
    
    # Step 2: 組合包含 PMID 元資料的 Context 文本
    context_str = ""
    for i, doc in enumerate(retrieved_docs, 1):
        pmid = doc.metadata.get("pmid", "N/A")
        title = doc.metadata.get("title", "")
        context_str += f"\n--- Document [{i}] (PMID: {pmid}) ---\nTitle: {title}\nContent: {doc.page_content}\n"
        
    # Step 3: 將 Context 與 Query 餵給 Ollama 生成回答
    full_prompt = PROMPT.format(context=context_str, question=query)
    
    print("\n [Ollama Llama-3-8B 正在生成]...")
    response = llm.invoke(full_prompt)
    
    return response, retrieved_docs

# =====================================================================
# 4. 端到端 (End-to-End) 測試
# =====================================================================
if __name__ == "__main__":
    test_question = "What are the clinical responses and side effects of PD-1 checkpoint blockades in NSCLC patients?"
    
    answer, docs = ask_biomedical_rag(test_question)
    
    print("\n==================== 最終生醫 RAG 回答結果 ====================")
    print(answer)
    print("\n==============================================================")