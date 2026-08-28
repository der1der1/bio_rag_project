#!/bin/bash

# 系統環境檢查腳本
# 確認所有必要組件是否就緒

echo "======================================================================"
echo "        生醫 RAG 系統環境檢查"
echo "======================================================================"
echo ""

# 顏色定義
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

check_passed=0
check_failed=0

# 檢查函數
check_item() {
    local name=$1
    local command=$2
    
    echo -n "檢查 $name... "
    
    if eval "$command" > /dev/null 2>&1; then
        echo -e "${GREEN}✓${NC}"
        ((check_passed++))
        return 0
    else
        echo -e "${RED}✗${NC}"
        ((check_failed++))
        return 1
    fi
}

check_file() {
    local name=$1
    local file=$2
    
    echo -n "檢查 $name... "
    
    if [ -f "$file" ] || [ -d "$file" ]; then
        echo -e "${GREEN}✓${NC}"
        ((check_passed++))
        return 0
    else
        echo -e "${RED}✗${NC} (未找到: $file)"
        ((check_failed++))
        return 1
    fi
}

echo "1. Python 環境"
echo "----------------------------------------------------------------------"
check_item "Python 3" "python3 --version"
check_item "pip" "pip --version"

echo ""
echo "2. 必要的 Python 套件"
echo "----------------------------------------------------------------------"
check_item "torch" "python3 -c 'import torch'"
check_item "transformers" "python3 -c 'import transformers'"
check_item "peft" "python3 -c 'import peft'"
check_item "datasets" "python3 -c 'import datasets'"
check_item "langchain" "python3 -c 'import langchain'"
check_item "chromadb" "python3 -c 'import chromadb'"

echo ""
echo "3. 模型檔案"
echo "----------------------------------------------------------------------"
check_file "Llama-3 基底模型" "models/Meta-Llama-3-8B-Instruct"
check_file "PubMedBERT Embeddings" "models/pubmedbert-base-embeddings"
check_file "ChromaDB 向量庫" "chroma_bio_db"

echo ""
echo "4. 訓練相關檔案"
echo "----------------------------------------------------------------------"
check_file "原始訓練腳本" "train_cpu.py"
check_file "評測腳本" "build_eval_dataset.py"
check_file "Advanced Retriever" "advanced_retriever.py"

echo ""
echo "5. 新建立的改進工具"
echo "----------------------------------------------------------------------"
check_file "QA 生成腳本" "generate_qa_dataset.py"
check_file "審核工具" "review_qa_dataset.py"
check_file "品質分析工具" "analyze_qa_quality.py"
check_file "重新訓練腳本" "train_with_custom_qa.py"
check_file "對比工具" "compare_results.py"
check_file "一鍵執行腳本" "improve_rag.sh"
check_file "完整文檔" "README_QA_IMPROVEMENT.md"
check_file "快速指南" "QUICKSTART.md"

echo ""
echo "6. ChromaDB 文獻數量檢查"
echo "----------------------------------------------------------------------"

if [ -d "chroma_bio_db" ]; then
    doc_count=$(python3 -c "
try:
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    import os
    
    embed_path = os.path.join('models', 'pubmedbert-base-embeddings')
    embeddings = HuggingFaceEmbeddings(model_name=embed_path, model_kwargs={'device': 'cpu'})
    vectorstore = Chroma(persist_directory='chroma_bio_db', embedding_function=embeddings)
    count = vectorstore._collection.count()
    print(count)
except Exception as e:
    print('0')
" 2>/dev/null)
    
    if [ "$doc_count" -gt 0 ]; then
        echo -e "${GREEN}✓${NC} ChromaDB 包含 $doc_count 份文獻"
        ((check_passed++))
    else
        echo -e "${RED}✗${NC} ChromaDB 中沒有文獻"
        ((check_failed++))
    fi
else
    echo -e "${RED}✗${NC} ChromaDB 資料夾不存在"
    ((check_failed++))
fi

echo ""
echo "======================================================================"
echo "檢查結果"
echo "======================================================================"
echo -e "通過: ${GREEN}$check_passed${NC}"
echo -e "失敗: ${RED}$check_failed${NC}"
echo ""

if [ $check_failed -eq 0 ]; then
    echo -e "${GREEN}✓ 系統就緒！可以開始執行改進流程${NC}"
    echo ""
    echo "下一步:"
    echo "  1. 閱讀說明: cat QUICKSTART.md"
    echo "  2. 執行改進: ./improve_rag.sh"
    echo "  或分步執行:"
    echo "  - python generate_qa_dataset.py    # 生成 QA 數據"
    echo "  - python analyze_qa_quality.py     # 分析品質"
    echo "  - python review_qa_dataset.py      # 人工審核"
    echo "  - python train_with_custom_qa.py   # 重新訓練"
    echo ""
else
    echo -e "${YELLOW}⚠ 發現 $check_failed 個問題，請先解決後再繼續${NC}"
    echo ""
    echo "常見問題解決:"
    echo ""
    echo "1. 缺少 Python 套件:"
    echo "   pip install torch transformers peft datasets langchain chromadb tqdm"
    echo ""
    echo "2. 缺少模型檔案:"
    echo "   請確認 models/ 目錄下有 Meta-Llama-3-8B-Instruct 和 pubmedbert-base-embeddings"
    echo ""
    echo "3. ChromaDB 中沒有文獻:"
    echo "   請先執行您的文獻導入腳本將 500 份 PubMed 文獻載入向量庫"
    echo ""
fi

echo "======================================================================"
