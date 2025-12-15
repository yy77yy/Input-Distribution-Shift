import torch
import copy
import numpy as np
from tqdm import tqdm
from utils.clustering import ClientClusterer
from utils.losses import DynamicLoss
from models.shift_encoder import ShiftEncoder

class ShiftAwareFL:
    def __init__(self, model, device, args):
        self.device = device
        self.args = args
        
        # 初始化专家模型
        self.experts = [copy.deepcopy(model).to(device) 
                       for _ in range(args.num_experts)]
        
        # 偏移编码器
        self.shift_encoder = ShiftEncoder(
            backbone=model,  # 共享 backbone
            feature_dim=512,
            phi_dim=args.phi_dim
        ).to(device)
        
        # 聚类器
        self.clusterer = ClientClusterer(num_experts=args.num_experts)
        
        # 客户端-簇分配
        self.client_assignments = None
        self.clustering_frozen = False
        
        # 动态损失
        self.dynamic_loss = DynamicLoss(
            alpha=args.alpha_t,
            beta_initial=args.beta_t_initial,
            beta_decay_rounds=args.beta_decay_rounds
        )
    
    def extract_phi(self, client_loader):
        """提取客户端的偏移向量 φ"""
        self.shift_encoder.eval()
        phi_list = []
        
        with torch.no_grad():
            for images, _ in client_loader:
                images = images.to(self.device)
                phi = self.shift_encoder(images)
                phi_list.append(phi.cpu())
        
        # 平均所有batch的φ，得到客户端级别的φ
        phi_client = torch.cat(phi_list, dim=0).mean(dim=0)
        return phi_client.numpy()
    
    def update_clustering(self, client_loaders, round_idx):
        """更新聚类（如果未冻结）"""
        if self.clustering_frozen:
            return 0.0
        
        # 提取所有客户端的 φ
        phi_vectors = []
        for loader in client_loaders:
            phi = self.extract_phi(loader)
            phi_vectors.append(phi)
        
        phi_vectors = np.array(phi_vectors)  # [num_clients, phi_dim]
        
        # 聚类
        assignments, migration_rate = self.clusterer.fit(phi_vectors)
        self.client_assignments = assignments
        
        print(f"\n🔄 Round {round_idx}: Migration Rate = {migration_rate:.2%}")
        print(f"   Cluster Distribution: {np.bincount(assignments)}")
        
        # 检查是否冻结
        if migration_rate < self.args.migration_threshold:
            self.clustering_frozen = True
            print(f"❄️  Clustering FROZEN at round {round_idx}!")
        
        return migration_rate
    
    def train_client(self, client_id, client_loader, round_idx):
        """单客户端训练"""
        # 获取该客户端的专家
        expert_id = self.client_assignments[client_id]
        model = copy.deepcopy(self.experts[expert_id])
        model.train()
        
        optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                    momentum=0.9, weight_decay=5e-4)
        
        # 同时训练 shift_encoder（如果未冻结）
        if not self.clustering_frozen:
            self.shift_encoder.train()
            phi_optimizer = torch.optim.Adam(self.shift_encoder.parameters(), 
                                            lr=0.001)
        
        for epoch in range(self.args.local_epochs):
            for images, labels in client_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                # 前向传播
                outputs = model(images)
                
                # 计算 φ
                if not self.clustering_frozen:
                    phi_batch = self.shift_encoder(images)
                else:
                    phi_batch = None
                
                # 动态损失
                if phi_batch is not None:
                    loss, task_loss, shift_loss, beta = self.dynamic_loss.compute(
                        outputs, labels, phi_batch, round_idx
                    )
                else:
                    criterion = torch.nn.CrossEntropyLoss()
                    loss = criterion(outputs, labels)
                
                # 反向传播
                optimizer.zero_grad()
                if not self.clustering_frozen:
                    phi_optimizer.zero_grad()
                
                loss.backward()
                optimizer.step()
                
                if not self.clustering_frozen:
                    phi_optimizer.step()
        
        return model.state_dict(), expert_id
    
    def aggregate(self, client_updates):
        """分组聚合：每个专家只聚合对应簇的客户端"""
        # 组织成 {expert_id: [model_states]}
        expert_updates = {i: [] for i in range(self.args.num_experts)}
        
        for model_state, expert_id in client_updates:
            expert_updates[expert_id].append(model_state)
        
        # 各专家内部 FedAvg
        for expert_id, updates in expert_updates.items():
            if len(updates) == 0:
                continue
            
            expert_dict = self.experts[expert_id].state_dict()
            
            for key in expert_dict.keys():
                expert_dict[key] = torch.stack(
                    [updates[i][key].float() for i in range(len(updates))],
                    dim=0
                ).mean(dim=0)
            
            self.experts[expert_id].load_state_dict(expert_dict)
    
    def test(self, test_loader):
        """测试：用所有专家的平均"""
        # 简化版：用第一个专家测试（也可以ensemble）
        self.experts[0].eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.experts[0](images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total