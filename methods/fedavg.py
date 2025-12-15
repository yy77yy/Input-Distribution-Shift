import torch
import copy
from tqdm import tqdm

class FedAvg:
    def __init__(self, model, device, args):
        self.global_model = model.to(device)
        self.device = device
        self.args = args
    
    def train_client(self, client_loader, round_idx):
        """单客户端本地训练"""
        model = copy.deepcopy(self.global_model)
        model.train()
        
        optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr, 
                                    momentum=0.9, weight_decay=5e-4)
        criterion = torch.nn.CrossEntropyLoss()
        
        for epoch in range(self.args.local_epochs):
            for images, labels in client_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        return model.state_dict()
    
    def aggregate(self, client_models):
        """全局聚合"""
        global_dict = self.global_model.state_dict()
        
        for key in global_dict.keys():
            global_dict[key] = torch.stack(
                [client_models[i][key].float() for i in range(len(client_models))], 
                dim=0
            ).mean(dim=0)
        
        self.global_model.load_state_dict(global_dict)
    
    def test(self, test_loader):
        """全局测试"""
        self.global_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total