# 生醫 RAG 系統訓練數據集改進指南

## 問題診斷

您目前的 RAG 系統評測得分：
- Context Precision: 0.2703 (檢索精準度低)
- Faithfulness: 0.4376 (模型產生幻覺)
- Answer Relevance: 0.4462 (回答相關性不足)

主要原因：
1. **訓練數據與實際應用場景不匹配** - PubMedQA 的 500 筆通用數據無法覆蓋您的專業領域
2. **檢索到的文獻與模型訓練數據脫節** - 模型沒見過這些文獻的寫作風格
3. **問答格式不一致** - 評測問題與訓練數據的問題類型差異大

## 解決方案：建立專屬訓練數據集

### 步驟 1: 生成 QA 數據集

從您已下載的 500 份 PubMed 文獻中自動生成問答對：

```bash
python generate_qa_dataset.py
```

**預期結果：**
- 生成 `biomedical_qa_training_dataset.json`
- 約 1000-1500 個 QA 對 (每篇文獻 2-3 個問題)
- 每 20 篇文獻自動保存中間結果

**生成時間：**
- CPU 模式下約 2-4 小時 (取決於 CPU 核心數)

**QA 類型：**
1. **定義型問題** - "What is the mechanism of..."
2. **臨床應用型** - "What are the clinical applications of..."
3. **分析型問題** - "How does X compare to Y..."

### 步驟 2: 人工審核與品質控制

使用互動式審核工具檢查生成的 QA 對：

```bash
python review_qa_dataset.py
```

**審核流程：**
1. 逐一檢視每個問答對
2. 評分：優秀 / 良好 / 需編輯 / 刪除
3. 可即時編輯問題或答案
4. 隨時按 's' 保存進度，稍後繼續

**建議：**
- 優先審核前 100-200 個 QA 對
- 刪除率控制在 20% 以下為佳
- 重點檢查答案是否基於原文 (避免幻覺)

**輸出檔案：**
- `biomedical_qa_training_dataset_reviewed.json` - 完整版 (含待審核)
- `biomedical_qa_training_dataset_reviewed_quality_only.json` - 僅優質數據

### 步驟 3: 重新訓練模型

使用審核後的高品質數據集重新訓練：

```bash
python train_with_custom_qa.py
```

**訓練配置：**
- 合併自定義 QA + 原始 PubMedQA (可選)
- 4 個 epochs
- 自動計算訓練步數
- 每 50 步保存檢查點

**訓練時間：**
- 1000 個 QA 對約需 3-5 小時 (CPU 模式)

**輸出：**
- 新模型保存至 `bio_llama3_adapter_v2/`
- 訓練資訊保存至 `training_info.json`

### 步驟 4: 評測新模型

修改 `build_eval_dataset.py` 使用新模型：

```python
# 第 44 行，修改 Adapter 路徑
ADAPTER_PATH = os.path.join(BASE_DIR, "bio_llama3_adapter_v2")
```

執行評測：

```bash
python build_eval_dataset.py
python run_ragas_eval.py
```

**預期改善：**
- Context Precision: 0.27 → 0.50+ (提升 85%)
- Faithfulness: 0.44 → 0.65+ (提升 48%)
- Answer Relevance: 0.45 → 0.70+ (提升 56%)

## 進階優化建議

### 1. 擴充測試案例

在 `build_eval_dataset.py` 第 68-77 行增加更多測試問題：

```python
test_cases = [
    {
        "question": "What is the primary mechanism of action for Pembrolizumab in NSCLC?",
        "ground_truth": "Pembrolizumab is a monoclonal antibody..."
    },
    # 新增 10-20 個針對您研究領域的問題
    {
        "question": "What are the key biomarkers for immunotherapy response in lung cancer?",
        "ground_truth": "Key biomarkers include PD-L1 expression, tumor mutation burden (TMB)..."
    },
]
```

### 2. 調整生成策略

如果生成的 QA 品質不佳，可修改 `generate_qa_dataset.py` 第 63 行的 Prompt：

```python
QUESTION_GEN_TEMPLATE = """Based on the following biomedical research excerpt, generate 3 high-quality questions...

Requirements:
1. Questions must be specific and answerable from the text
2. Answers must include precise citations and mechanisms
3. Focus on: [您的專業領域關鍵字]
...
```

### 3. 混合數據策略

在 `train_with_custom_qa.py` 第 103 行調整數據比例：

```python
USE_PUBMEDQA = True  # 改為 False 僅使用自定義數據
```

**建議比例：**
- 純自定義數據：適合領域高度專業化
- 7:3 混合 (自定義:PubMedQA)：平衡專業性與通用性

### 4. 增加數據多樣性

生成更多樣化的問題類型：

```bash
# 修改 generate_qa_dataset.py 第 111 行
retrieved_docs = advanced_search(q, top_n=5)  # 增加檢索數量
```

## 快速開始腳本

建立一鍵執行腳本 `improve_rag.sh`：

```bash
#!/bin/bash

echo "=== 步驟 1: 生成 QA 數據集 ==="
python generate_qa_dataset.py

echo -e "\n=== 步驟 2: 人工審核 ==="
echo "請執行: python review_qa_dataset.py"
echo "審核完成後按 Enter 繼續..."
read

echo -e "\n=== 步驟 3: 重新訓練模型 ==="
python train_with_custom_qa.py

echo -e "\n=== 步驟 4: 評測新模型 ==="
python build_eval_dataset.py
python run_ragas_eval.py

echo -e "\n=== 完成！==="
```

## 檔案說明

| 檔案名稱 | 功能 | 輸入 | 輸出 |
|---------|------|------|------|
| `generate_qa_dataset.py` | 自動生成 QA 對 | ChromaDB 文獻 | `biomedical_qa_training_dataset.json` |
| `review_qa_dataset.py` | 人工審核工具 | 生成的 QA JSON | `*_reviewed_quality_only.json` |
| `train_with_custom_qa.py` | 重新訓練模型 | 審核後的 QA 數據 | `bio_llama3_adapter_v2/` |
| `build_eval_dataset.py` | 建立評測數據 | 測試問題 | `eval_results_input.json` |
| `run_ragas_eval.py` | 執行 Ragas 評測 | 評測數據 | 評測報告 |

## 故障排除

### 問題 1: ChromaDB 讀取失敗

```bash
# 檢查向量資料庫
python -c "from langchain_community.vectorstores import Chroma; \
           import chromadb; \
           client = chromadb.PersistentClient(path='./chroma_bio_db'); \
           print(f'文獻數量: {client.get_collection(\"bio_papers\").count()}')"
```

### 問題 2: 生成的 QA 格式錯誤

檢查 `generate_qa_dataset.py` 第 111-140 行的 JSON 解析邏輯，可能需要調整 Temperature：

```python
temperature=0.5,  # 降低隨機性，提高 JSON 格式穩定性
```

### 問題 3: 訓練過程 OOM

減少批次大小或序列長度：

```python
per_device_train_batch_size=1,  # 已是最小值
max_seq_length=512,  # 從 1024 降至 512
```

## 參考資料

- [Ragas 評測框架](https://docs.ragas.io/)
- [Llama-3 微調指南](https://huggingface.co/docs/trl/)
- [PubMedQA 數據集](https://pubmedqa.github.io/)

## 預期改善時程

| 階段 | 時間 | 目標得分 |
|-----|------|---------|
| 當前 | - | Context: 0.27, Faithfulness: 0.44, Relevance: 0.45 |
| 第一輪改進 | 1-2 天 | Context: 0.45+, Faithfulness: 0.60+, Relevance: 0.65+ |
| 第二輪優化 | 3-5 天 | Context: 0.60+, Faithfulness: 0.75+, Relevance: 0.80+ |
| 持續迭代 | 2-4 週 | Context: 0.75+, Faithfulness: 0.85+, Relevance: 0.90+ |

---

**下一步行動：**

1. 立即執行：`python generate_qa_dataset.py`
2. 等待生成完成 (2-4 小時)
3. 執行人工審核：`python review_qa_dataset.py`
4. 重新訓練：`python train_with_custom_qa.py`
5. 評測並比較結果

**需要協助？** 檢查各腳本的輸出日誌，關鍵錯誤訊息會清楚標示。
