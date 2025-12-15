import torch
import torch.nn as nn

class DynamicLoss:
    """动态加权损失：α(t)·L_task + β(t)·L_shift"""
    def __init__(self, alpha=1.0, beta_initial=1.0, beta_decay_rounds=30):
        self.alpha = alpha
        self.beta_initial = beta_initial
        self.beta_decay_rounds = beta_decay_rounds
        self.task_loss_fn = nn.CrossEntropyLoss()
    
    def get_beta(self, round_idx):
        """计算当前轮次的 β(t)"""
        if round_idx >= self.beta_decay_rounds:
            return 0.1
        return max(0.1, self.beta_initial - round_idx / self.beta_decay_rounds * 0.9)
    
    def compute(self, outputs, labels, phi_batch, round_idx):
        """
        Args:
            outputs: 模型输出
            labels: 真实标签
            phi_batch: 偏移向量
            round_idx: 当前轮次
        Returns:
            total_loss, task_loss, shift_loss, beta
        """
        from models.shift_encoder import ShiftLoss
        
        task_loss = self.task_loss_fn(outputs, labels)
        
        # 计算 shift loss
        shift_loss_fn = ShiftLoss()
        shift_loss = shift_loss_fn(phi_batch)
        
        beta = self.get_beta(round_idx)
        total_loss = self.alpha * task_loss + beta * shift_loss
        
        return total_loss, task_loss.item(), shift_loss.item(), beta