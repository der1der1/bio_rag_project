"""
QA 數據集品質分析工具

功能:
  1. 統計 QA 數據集的各項指標
  2. 分析問題與答案的長度分布
  3. 檢測重複問題
  4. 評估數據多樣性
  5. 生成數據品質報告
"""

import json
import os
from collections import Counter
import re

def load_qa_dataset(file_path):
    """載入 QA 數據集"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"載入失敗: {e}")
        return []

def analyze_lengths(qa_pairs):
    """分析長度分布"""
    q_lengths = [len(qa['question']) for qa in qa_pairs]
    a_lengths = [len(qa['answer']) for qa in qa_pairs]
    
    return {
        'question': {
            'avg': sum(q_lengths) / len(q_lengths) if q_lengths else 0,
            'min': min(q_lengths) if q_lengths else 0,
            'max': max(q_lengths) if q_lengths else 0,
            'median': sorted(q_lengths)[len(q_lengths)//2] if q_lengths else 0
        },
        'answer': {
            'avg': sum(a_lengths) / len(a_lengths) if a_lengths else 0,
            'min': min(a_lengths) if a_lengths else 0,
            'max': max(a_lengths) if a_lengths else 0,
            'median': sorted(a_lengths)[len(a_lengths)//2] if a_lengths else 0
        }
    }

def detect_duplicates(qa_pairs):
    """檢測重複問題"""
    questions = [qa['question'].lower().strip() for qa in qa_pairs]
    question_counts = Counter(questions)
    duplicates = {q: c for q, c in question_counts.items() if c > 1}
    return duplicates

def analyze_question_types(qa_pairs):
    """分析問題類型"""
    patterns = {
        'What': r'^What\s',
        'How': r'^How\s',
        'Why': r'^Why\s',
        'Which': r'^Which\s',
        'When': r'^When\s',
        'Where': r'^Where\s',
        'Who': r'^Who\s',
        'Definition': r'define|definition|meaning',
        'Comparison': r'compar|differ|versus|vs\.|between',
        'Mechanism': r'mechanism|process|pathway|work',
        'Clinical': r'clinical|patient|treatment|therapy|therapeutic',
        'Other': r'.*'
    }
    
    type_counts = {ptype: 0 for ptype in patterns.keys()}
    
    for qa in qa_pairs:
        question = qa['question']
        matched = False
        for ptype, pattern in patterns.items():
            if ptype != 'Other' and re.search(pattern, question, re.IGNORECASE):
                type_counts[ptype] += 1
                matched = True
                break
        if not matched:
            type_counts['Other'] += 1
    
    return type_counts

def analyze_quality_distribution(qa_pairs):
    """分析品質分布 (如果有品質標籤)"""
    if not qa_pairs or 'quality' not in qa_pairs[0]:
        return None
    
    quality_counts = Counter([qa.get('quality', 'unknown') for qa in qa_pairs])
    return dict(quality_counts)

def check_data_quality(qa_pairs):
    """檢查數據品質問題"""
    issues = {
        'too_short_question': [],
        'too_short_answer': [],
        'missing_fields': [],
        'suspicious_content': []
    }
    
    for i, qa in enumerate(qa_pairs):
        # 檢查必要欄位
        if 'question' not in qa or 'answer' not in qa:
            issues['missing_fields'].append(i)
            continue
        
        # 問題太短 (< 15 字元)
        if len(qa['question']) < 15:
            issues['too_short_question'].append((i, qa['question']))
        
        # 答案太短 (< 30 字元)
        if len(qa['answer']) < 30:
            issues['too_short_answer'].append((i, qa['answer'][:50]))
        
        # 可疑內容 (例如包含"無法回答"等)
        suspicious_phrases = ['cannot answer', 'insufficient information', 'not provided', 
                            'unclear', 'unable to determine']
        if any(phrase in qa['answer'].lower() for phrase in suspicious_phrases):
            issues['suspicious_content'].append((i, qa['question'][:50]))
    
    return issues

def generate_report(file_path):
    """生成完整品質報告"""
    print("="*80)
    print(f"QA 數據集品質分析報告")
    print(f"檔案: {file_path}")
    print("="*80)
    print()
    
    qa_pairs = load_qa_dataset(file_path)
    
    if not qa_pairs:
        print("錯誤: 無法載入數據或數據為空")
        return
    
    # 基本統計
    print(f"📊 基本統計")
    print("-"*80)
    print(f"總 QA 對數量: {len(qa_pairs)}")
    
    # 長度分析
    print(f"\n📏 長度分析")
    print("-"*80)
    lengths = analyze_lengths(qa_pairs)
    
    print(f"問題長度統計:")
    print(f"  平均: {lengths['question']['avg']:.1f} 字元")
    print(f"  中位數: {lengths['question']['median']:.0f} 字元")
    print(f"  範圍: {lengths['question']['min']} - {lengths['question']['max']} 字元")
    
    print(f"\n答案長度統計:")
    print(f"  平均: {lengths['answer']['avg']:.1f} 字元")
    print(f"  中位數: {lengths['answer']['median']:.0f} 字元")
    print(f"  範圍: {lengths['answer']['min']} - {lengths['answer']['max']} 字元")
    
    # 問題類型分析
    print(f"\n🔍 問題類型分布")
    print("-"*80)
    type_counts = analyze_question_types(qa_pairs)
    total = len(qa_pairs)
    
    for qtype, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            percentage = (count / total) * 100
            bar = "█" * int(percentage / 2)
            print(f"{qtype:15s}: {count:4d} ({percentage:5.1f}%) {bar}")
    
    # 品質分布 (如果有)
    quality_dist = analyze_quality_distribution(qa_pairs)
    if quality_dist:
        print(f"\n⭐ 品質分布")
        print("-"*80)
        for quality, count in sorted(quality_dist.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total) * 100
            print(f"{quality:15s}: {count:4d} ({percentage:5.1f}%)")
    
    # 重複檢測
    print(f"\n🔄 重複問題檢測")
    print("-"*80)
    duplicates = detect_duplicates(qa_pairs)
    if duplicates:
        print(f"發現 {len(duplicates)} 個重複問題:")
        for q, count in list(duplicates.items())[:5]:
            print(f"  [{count}x] {q[:70]}...")
        if len(duplicates) > 5:
            print(f"  ... 及其他 {len(duplicates) - 5} 個重複問題")
    else:
        print("✓ 未發現重複問題")
    
    # 品質問題檢查
    print(f"\n⚠️  品質問題檢測")
    print("-"*80)
    issues = check_data_quality(qa_pairs)
    
    total_issues = sum(len(v) for v in issues.values())
    
    if total_issues == 0:
        print("✓ 未發現明顯品質問題")
    else:
        if issues['missing_fields']:
            print(f"缺少必要欄位: {len(issues['missing_fields'])} 個")
        
        if issues['too_short_question']:
            print(f"問題過短 (< 15 字元): {len(issues['too_short_question'])} 個")
            for i, q in issues['too_short_question'][:3]:
                print(f"  [{i}] {q}")
        
        if issues['too_short_answer']:
            print(f"答案過短 (< 30 字元): {len(issues['too_short_answer'])} 個")
            for i, a in issues['too_short_answer'][:3]:
                print(f"  [{i}] {a}...")
        
        if issues['suspicious_content']:
            print(f"可疑內容: {len(issues['suspicious_content'])} 個")
            for i, q in issues['suspicious_content'][:3]:
                print(f"  [{i}] {q}...")
    
    # 樣本展示
    print(f"\n📝 隨機樣本")
    print("-"*80)
    import random
    samples = random.sample(qa_pairs, min(3, len(qa_pairs)))
    
    for i, qa in enumerate(samples, 1):
        print(f"\n[樣本 {i}]")
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer'][:150]}{'...' if len(qa['answer']) > 150 else ''}")
        if 'quality' in qa:
            print(f"品質: {qa['quality']}")
    
    # 總結與建議
    print(f"\n💡 改進建議")
    print("-"*80)
    
    avg_q_len = lengths['question']['avg']
    avg_a_len = lengths['answer']['avg']
    
    suggestions = []
    
    if avg_q_len < 40:
        suggestions.append("• 問題平均長度較短，建議生成更具體詳細的問題")
    
    if avg_a_len < 100:
        suggestions.append("• 答案平均長度較短，建議增加更多細節和引用")
    
    if duplicates and len(duplicates) > len(qa_pairs) * 0.05:
        suggestions.append(f"• 重複問題比例 {len(duplicates)/len(qa_pairs)*100:.1f}%，建議去重")
    
    if len(issues['suspicious_content']) > len(qa_pairs) * 0.1:
        suggestions.append("• 超過 10% 的答案包含可疑內容，建議人工審核")
    
    question_type_diversity = len([c for c in type_counts.values() if c > 0])
    if question_type_diversity < 5:
        suggestions.append("• 問題類型多樣性不足，建議增加不同類型的問題")
    
    if suggestions:
        for suggestion in suggestions:
            print(suggestion)
    else:
        print("✓ 數據集品質良好，可以直接用於訓練")
    
    print("\n" + "="*80)


def main():
    """主程式"""
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        # 預設檔案
        file_path = "biomedical_qa_training_dataset.json"
        
        # 如果有審核版本，優先使用
        if os.path.exists("biomedical_qa_training_dataset_reviewed_quality_only.json"):
            file_path = "biomedical_qa_training_dataset_reviewed_quality_only.json"
    
    if not os.path.exists(file_path):
        print(f"錯誤: 找不到檔案 '{file_path}'")
        print(f"\n使用方式: python analyze_qa_quality.py [QA數據集檔案路徑]")
        return
    
    generate_report(file_path)


if __name__ == "__main__":
    main()
