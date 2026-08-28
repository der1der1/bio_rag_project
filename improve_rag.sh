#!/bin/bash

# 生醫 RAG 系統改進自動化腳本
# 用途：從文獻生成 QA 數據集並重新訓練模型

set -e  # 遇到錯誤立即退出

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

echo "======================================================================"
echo "        生醫 RAG 系統訓練數據集改進流程"
echo "======================================================================"
echo ""

# 顏色定義
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# ======================================================================
# 步驟 1: 生成 QA 數據集
# ======================================================================
echo -e "${YELLOW}[步驟 1/4] 從 PubMed 文獻生成 QA 數據集${NC}"
echo "----------------------------------------------------------------------"

if [ -f "biomedical_qa_training_dataset.json" ]; then
    echo -e "${YELLOW}警告: 發現現有的 QA 數據集檔案${NC}"
    read -p "是否要重新生成? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        mv biomedical_qa_training_dataset.json biomedical_qa_training_dataset.json.backup
        echo "已備份現有檔案至 .backup"
        python generate_qa_dataset.py
    else
        echo "跳過生成，使用現有檔案"
    fi
else
    echo "開始生成 QA 數據集 (預計 2-4 小時)..."
    python generate_qa_dataset.py
fi

# 檢查生成結果
if [ ! -f "biomedical_qa_training_dataset.json" ]; then
    echo -e "${RED}錯誤: QA 數據集生成失敗${NC}"
    exit 1
fi

# 顯示生成統計
QA_COUNT=$(python -c "import json; data=json.load(open('biomedical_qa_training_dataset.json')); print(len(data))")
echo -e "${GREEN}✓ 成功生成 ${QA_COUNT} 個 QA 對${NC}"
echo ""

# ======================================================================
# 步驟 2: 人工審核 (互動式)
# ======================================================================
echo -e "${YELLOW}[步驟 2/4] 人工審核與品質控制${NC}"
echo "----------------------------------------------------------------------"

if [ -f "biomedical_qa_training_dataset_reviewed_quality_only.json" ]; then
    echo -e "${YELLOW}發現已審核的數據集${NC}"
    read -p "是否要繼續審核或重新審核? (c=繼續/n=跳過/r=重新開始): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Cc]$ ]]; then
        python review_qa_dataset.py
    elif [[ $REPLY =~ ^[Rr]$ ]]; then
        rm -f biomedical_qa_training_dataset_reviewed*.json
        python review_qa_dataset.py
    else
        echo "使用現有審核結果"
    fi
else
    echo "啟動互動式審核工具..."
    echo ""
    echo "審核提示:"
    echo "  - 可隨時按 's' 保存進度"
    echo "  - 建議先審核 100-200 個樣本"
    echo "  - 重點檢查答案是否基於原文"
    echo ""
    read -p "按 Enter 開始審核..." 
    python review_qa_dataset.py
fi

# 檢查審核結果
if [ ! -f "biomedical_qa_training_dataset_reviewed_quality_only.json" ]; then
    echo -e "${YELLOW}警告: 未找到審核後的優質數據集${NC}"
    echo "將使用原始生成的數據集繼續訓練"
else
    QUALITY_COUNT=$(python -c "import json; data=json.load(open('biomedical_qa_training_dataset_reviewed_quality_only.json')); print(len(data))")
    echo -e "${GREEN}✓ 審核完成，保留 ${QUALITY_COUNT} 個高品質 QA 對${NC}"
fi
echo ""

# ======================================================================
# 步驟 3: 重新訓練模型
# ======================================================================
echo -e "${YELLOW}[步驟 3/4] 使用新數據集重新訓練模型${NC}"
echo "----------------------------------------------------------------------"

if [ -d "bio_llama3_adapter_v2" ]; then
    echo -e "${YELLOW}發現現有的 v2 模型${NC}"
    read -p "是否要重新訓練? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        mv bio_llama3_adapter_v2 bio_llama3_adapter_v2.backup
        echo "已備份至 bio_llama3_adapter_v2.backup"
        echo "開始訓練 (預計 3-5 小時)..."
        python train_with_custom_qa.py
    else
        echo "跳過訓練，使用現有模型"
    fi
else
    echo "開始訓練新模型 (預計 3-5 小時)..."
    echo "訓練過程中會定期保存檢查點..."
    python train_with_custom_qa.py
fi

# 檢查訓練結果
if [ ! -d "bio_llama3_adapter_v2" ]; then
    echo -e "${RED}錯誤: 模型訓練失敗${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 模型訓練完成${NC}"
echo ""

# ======================================================================
# 步驟 4: 評測新模型
# ======================================================================
echo -e "${YELLOW}[步驟 4/4] 評測新訓練的模型${NC}"
echo "----------------------------------------------------------------------"

# 備份舊評測結果
if [ -f "eval_results_input.json" ]; then
    mv eval_results_input.json eval_results_input_old.json.backup
fi

echo "執行 RAG 評測..."
python build_eval_dataset.py

echo "計算 Ragas 評測指標..."
python run_ragas_eval.py

echo ""
echo -e "${GREEN}======================================================================"
echo "                        改進流程完成！"
echo "======================================================================${NC}"
echo ""
echo "生成的檔案:"
echo "  📊 QA 數據集: biomedical_qa_training_dataset_reviewed_quality_only.json"
echo "  🤖 新模型: bio_llama3_adapter_v2/"
echo "  📈 評測結果: local_evaluation_report.csv"
echo ""
echo "下一步建議:"
echo "  1. 檢視評測報告比較新舊模型效果"
echo "  2. 如果效果仍不理想，增加更多審核數據"
echo "  3. 調整 advanced_retriever.py 的檢索參數"
echo ""
echo "詳細說明請參閱: README_QA_IMPROVEMENT.md"
echo ""
