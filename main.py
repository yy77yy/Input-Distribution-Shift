# shift_aware_fl/main.py

import torch
import os
import json
from shift_aware_fl.config import get_args
from data.cifar10_loader import get_cifar10, create_noniid_split, get_client_loaders  # 导入数据加载函数
from models.resnet import ResNet18
from methods.fedavg import FedAvg
from methods.shift_aware_fl import ShiftAwareFL

def main():
    args = get_args()
    print(f"\n{'='*60}")
    print(f"🚀 Running: {args.method.upper()}")
    print(f"{'='*60}\n")
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # 加载数据（使用 args.data_dir，默认是 '../data'，不会重复下载）
    print(f"📂 Loading data from: {os.path.abspath(args.data_dir)}")
    train_dataset, test_dataset = get_cifar10(data_dir=args.data_dir)
    
    client_indices = create_noniid_split(
        train_dataset, 
        args.num_clients, 
        args.num_classes,
        noniid_type=args.noniid_type,
        alpha=args.alpha
    )
    
    client_loaders, test_loader = get_client_loaders(
        train_dataset, test_dataset, client_indices, args.batch_size
    )
    
    # 初始化模型
    model = ResNet18(num_classes=args.num_classes)
    
    # 选择方法
    if args.method == 'fedavg':
        trainer = FedAvg(model, device, args)
    elif args.method == 'shift_aware':
        trainer = ShiftAwareFL(model, device, args)
    else:
        raise NotImplementedError
    
    # 训练日志
    results = {'test_acc': [], 'migration_rate': []}
    
    # 主训练循环
    for round_idx in range(args.rounds):
        print(f"\n📍 Round {round_idx+1}/{args.rounds}")
        
        # Shift-Aware 专属：更新聚类
        if args.method == 'shift_aware':
            if round_idx % args.cluster_freq == 0:
                migration = trainer.update_clustering(client_loaders, round_idx)
                results['migration_rate'].append(migration)
        
        # 客户端训练
        client_updates = []
        for client_id, loader in enumerate(client_loaders):
            if args.method == 'shift_aware':
                update, expert_id = trainer.train_client(client_id, loader, round_idx)
                client_updates.append((update, expert_id))
            else:
                update = trainer.train_client(loader, round_idx)
                client_updates.append(update)
        
        # 服务器聚合
        trainer.aggregate(client_updates)
        
        # 测试
        test_acc = trainer.test(test_loader)
        results['test_acc'].append(test_acc)
        print(f"✅ Test Accuracy: {test_acc:.2f}%")
    
    # 保存结果
    os.makedirs(args.log_dir, exist_ok=True)
    with open(f"{args.log_dir}/{args.method}_results.json", 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n🎉 Training Complete! Best Acc: {max(results['test_acc']):.2f}%")

if __name__ == '__main__':
    main()