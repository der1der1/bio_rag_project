"""
人工審核與品質控制工具

功能:
  1. 載入自動生成的 QA 數據集
  2. 提供互動式介面進行人工審核
  3. 標記品質等級 (優秀/良好/需修改/刪除)
  4. 支援即時編輯問題與答案
  5. 輸出經審核的高品質數據集
"""

import json
import os
from typing import List, Dict

class QAReviewer:
    def __init__(self, input_file: str):
        self.input_file = input_file
        self.qa_pairs = []
        self.current_index = 0
        self.reviewed_pairs = []
        self.statistics = {
            'total': 0,
            'excellent': 0,
            'good': 0,
            'needs_edit': 0,
            'deleted': 0,
            'pending': 0
        }
        
    def load_data(self):
        """載入 QA 數據集"""
        try:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                self.qa_pairs = json.load(f)
            self.statistics['total'] = len(self.qa_pairs)
            self.statistics['pending'] = len(self.qa_pairs)
            print(f"成功載入 {len(self.qa_pairs)} 個 QA 對")
            return True
        except Exception as e:
            print(f"載入失敗: {e}")
            return False
    
    def display_qa(self, index: int):
        """顯示當前 QA 對"""
        if index >= len(self.qa_pairs):
            return False
        
        qa = self.qa_pairs[index]
        print(f"\n{'='*70}")
        print(f"進度: [{index + 1}/{len(self.qa_pairs)}]")
        print(f"{'='*70}")
        print(f"\n【問題】")
        print(f"{qa['question']}\n")
        print(f"【答案】")
        print(f"{qa['answer']}\n")
        
        if 'source' in qa:
            print(f"【來源】{qa['source']}")
        
        if 'context' in qa and len(qa['context']) > 0:
            context_preview = qa['context'][:200] + "..." if len(qa['context']) > 200 else qa['context']
            print(f"\n【原文摘要】\n{context_preview}")
        
        print(f"\n{'-'*70}")
        return True
    
    def review_single(self, index: int):
        """審核單一 QA 對"""
        if not self.display_qa(index):
            return None
        
        print("\n審核選項:")
        print("  1. 優秀 (Excellent) - 直接採用")
        print("  2. 良好 (Good) - 直接採用")
        print("  3. 編輯 (Edit) - 修改後採用")
        print("  4. 刪除 (Delete) - 品質不佳")
        print("  5. 顯示完整原文 (Show full context)")
        print("  s. 保存進度並退出")
        print("  q. 退出不保存")
        
        while True:
            choice = input("\n請選擇 (1-5/s/q): ").strip().lower()
            
            if choice == '1':
                self.qa_pairs[index]['quality'] = 'excellent'
                self.statistics['excellent'] += 1
                self.statistics['pending'] -= 1
                return 'next'
            
            elif choice == '2':
                self.qa_pairs[index]['quality'] = 'good'
                self.statistics['good'] += 1
                self.statistics['pending'] -= 1
                return 'next'
            
            elif choice == '3':
                return self.edit_qa(index)
            
            elif choice == '4':
                self.qa_pairs[index]['quality'] = 'deleted'
                self.statistics['deleted'] += 1
                self.statistics['pending'] -= 1
                print("✓ 已標記為刪除")
                return 'next'
            
            elif choice == '5':
                if 'context' in self.qa_pairs[index]:
                    print(f"\n【完整原文】\n{self.qa_pairs[index]['context']}\n")
                else:
                    print("無原文資訊")
                continue
            
            elif choice == 's':
                return 'save'
            
            elif choice == 'q':
                return 'quit'
            
            else:
                print("無效選項，請重新輸入")
    
    def edit_qa(self, index: int):
        """編輯 QA 對"""
        qa = self.qa_pairs[index]
        
        print("\n編輯模式 (直接按 Enter 保持原內容)")
        
        new_question = input(f"\n新問題 (原: {qa['question'][:50]}...): ").strip()
        if new_question:
            qa['question'] = new_question
        
        new_answer = input(f"\n新答案 (原: {qa['answer'][:50]}...): ").strip()
        if new_answer:
            qa['answer'] = new_answer
        
        qa['quality'] = 'edited'
        qa['human_reviewed'] = True
        self.statistics['needs_edit'] += 1
        self.statistics['pending'] -= 1
        
        print("✓ 編輯完成")
        return 'next'
    
    def save_progress(self, output_file: str = None):
        """保存審核進度"""
        if output_file is None:
            output_file = self.input_file.replace('.json', '_reviewed.json')
        
        # 分離已審核和待審核的數據
        reviewed = [qa for qa in self.qa_pairs if 'quality' in qa]
        pending = [qa for qa in self.qa_pairs if 'quality' not in qa]
        
        # 保存完整數據 (包含待審核)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.qa_pairs, f, ensure_ascii=False, indent=2)
        
        # 保存僅包含優質數據的版本 (排除刪除的)
        high_quality = [qa for qa in reviewed if qa.get('quality') != 'deleted']
        quality_file = output_file.replace('.json', '_quality_only.json')
        with open(quality_file, 'w', encoding='utf-8') as f:
            json.dump(high_quality, f, ensure_ascii=False, indent=2)
        
        print(f"\n保存成功:")
        print(f"  完整檔案: {output_file}")
        print(f"  優質檔案: {quality_file} ({len(high_quality)} 個 QA 對)")
        
        return output_file
    
    def show_statistics(self):
        """顯示統計資訊"""
        print(f"\n{'='*70}")
        print("審核統計")
        print(f"{'='*70}")
        print(f"總數量:     {self.statistics['total']}")
        print(f"優秀:       {self.statistics['excellent']}")
        print(f"良好:       {self.statistics['good']}")
        print(f"已編輯:     {self.statistics['needs_edit']}")
        print(f"已刪除:     {self.statistics['deleted']}")
        print(f"待審核:     {self.statistics['pending']}")
        
        reviewed = self.statistics['total'] - self.statistics['pending']
        if reviewed > 0:
            keep_rate = (reviewed - self.statistics['deleted']) / reviewed * 100
            print(f"\n保留率:     {keep_rate:.1f}%")
            print(f"審核進度:   {reviewed / self.statistics['total'] * 100:.1f}%")
    
    def run(self):
        """執行審核流程"""
        if not self.load_data():
            return
        
        print("\n開始人工審核流程...")
        print("提示: 您可以隨時按 's' 保存進度並退出\n")
        
        index = 0
        while index < len(self.qa_pairs):
            # 跳過已審核的項目
            if 'quality' in self.qa_pairs[index]:
                index += 1
                continue
            
            result = self.review_single(index)
            
            if result == 'next':
                index += 1
            elif result == 'save':
                self.save_progress()
                self.show_statistics()
                print("\n進度已保存，可稍後繼續審核")
                break
            elif result == 'quit':
                confirm = input("\n確定要退出而不保存? (y/n): ").strip().lower()
                if confirm == 'y':
                    break
            else:
                break
        
        if index >= len(self.qa_pairs):
            print("\n恭喜！所有 QA 對審核完成！")
            self.save_progress()
        
        self.show_statistics()


def main():
    """主程式"""
    print("="*70)
    print("生醫 QA 數據集人工審核工具")
    print("="*70)
    
    # 預設輸入檔案
    default_file = "biomedical_qa_training_dataset.json"
    
    input_file = input(f"\n請輸入 QA 數據集檔案路徑 (Enter 使用預設: {default_file}): ").strip()
    
    if not input_file:
        input_file = default_file
    
    if not os.path.exists(input_file):
        print(f"錯誤: 找不到檔案 '{input_file}'")
        return
    
    reviewer = QAReviewer(input_file)
    reviewer.run()


if __name__ == "__main__":
    main()
