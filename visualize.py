import json
import matplotlib.pyplot as plt
import numpy as np

def plot_comparison(methods=['fedavg', 'shift_aware'], log_dir='logs/'):
    """对比不同方法的性能曲线"""
    plt.figure(figsize=(12, 5))
    
    # 子图1：测试准确率
    plt.subplot(1, 2, 1)
    for method in methods:
        with open(f"{log_dir}/{method}_results.json", 'r') as f:
            data = json.load(f)
        plt.plot(data['test_acc'], label=method.upper(), linewidth=2)
    
    plt.xlabel('Communication Round')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Test Accuracy Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：迁移率（仅 Shift-Aware）
    if 'shift_aware' in methods:
        plt.subplot(1, 2, 2)
        with open(f"{log_dir}/shift_aware_results.json", 'r') as f:
            data = json.load(f)
        
        migration = data.get('migration_rate', [])
        if migration:
            rounds = np.arange(0, len(migration)*5, 5)  # 每5轮聚类一次
            plt.plot(rounds, migration, 'o-', color='red', linewidth=2)
            plt.axhline(y=0.1, color='green', linestyle='--', 
                       label='Freeze Threshold (10%)')
            plt.xlabel('Communication Round')
            plt.ylabel('Migration Rate')
            plt.title('Clustering Stability')
            plt.legend()
            plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{log_dir}/comparison.png', dpi=300, bbox_inches='tight')
    print(f"📊 Saved to {log_dir}/comparison.png")

if __name__ == '__main__':
    plot_comparison()