# shift_aware_fl/data/cifar10_loader.py

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def get_cifar10(data_dir):  # 注意：这里传入 data_dir
    """加载 CIFAR-10 数据集"""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                             (0.2023, 0.1994, 0.2010))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                             (0.2023, 0.1994, 0.2010))
    ])
    
    # 使用传入的 data_dir，并设置 download=True（如果文件存在，不会重复下载）
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, 
                                     download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, 
                                    download=True, transform=transform_test)
    
    return train_dataset, test_dataset


def create_noniid_split(dataset, num_clients, num_classes=10, 
                        noniid_type='extreme', alpha=0.5):
    """
    创建 Non-IID 数据划分
    
    Args:
        dataset: CIFAR-10 训练集
        num_clients: 客户端数量
        num_classes: 类别数
        noniid_type: 'extreme' (每客户端1类) 或 'dirichlet'
        alpha: Dirichlet 分布参数
    
    Returns:
        client_data_indices: list of lists, 每个客户端的样本索引
    """
    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    if noniid_type == 'extreme':
        # 极端 Non-IID：每个客户端只有一个类别
        client_data_indices = [[] for _ in range(num_clients)]
        
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            np.random.shuffle(idx_c)
            client_id = c % num_clients
            client_data_indices[client_id].extend(idx_c.tolist())
    
    elif noniid_type == 'dirichlet':
        # Dirichlet 分布划分
        client_data_indices = [[] for _ in range(num_clients)]
        
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            np.random.shuffle(idx_c)
            
            # 使用 Dirichlet 分布分配样本
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            
            splits = np.split(idx_c, proportions)
            for i, split in enumerate(splits):
                client_data_indices[i].extend(split.tolist())
    
    # 打印每个客户端的类别分布（用于验证）
    print("\n📊 Client Data Distribution:")
    for i, indices in enumerate(client_data_indices):
        client_labels = labels[indices]
        unique, counts = np.unique(client_labels, return_counts=True)
        print(f"Client {i}: {dict(zip(unique, counts))}")
    
    return client_data_indices


def get_client_loaders(train_dataset, test_dataset, client_indices, 
                       batch_size=64, num_workers=2):
    """为每个客户端创建 DataLoader"""
    client_train_loaders = []
    
    for indices in client_indices:
        subset = Subset(train_dataset, indices)
        loader = DataLoader(subset, batch_size=batch_size, 
                          shuffle=True, num_workers=num_workers)
        client_train_loaders.append(loader)
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=num_workers)
    
    return client_train_loaders, test_loader