import torch
import torch.nn as nn
import torch.nn.functional as F

class ShiftEncoder(nn.Module):
    """
    偏移编码器 Enc_φ
    输入：图像
    输出：低维偏移向量 φ (捕捉风格/分布偏移)
    """
    def __init__(self, backbone, feature_dim=512, phi_dim=128):
        super(ShiftEncoder, self).__init__()
        self.backbone = backbone  # 共享 ResNet backbone
        
        # 投影头（类似 SimCLR）
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, phi_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, 3, 32, 32]
        Returns:
            phi: 偏移向量 [B, phi_dim]
        """
        _, features = self.backbone(x, return_features=True)
        phi = self.projector(features)
        phi = F.normalize(phi, dim=1)  # L2 归一化
        return phi


class ShiftLoss(nn.Module):
    """
    自监督对比损失（简化版 SimCLR）
    目的：让同客户端的数据在 φ 空间聚集
    """
    def __init__(self, temperature=0.5):
        super(ShiftLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, phi_batch):
        """
        Args:
            phi_batch: [B, phi_dim]，同一客户端的一批样本
        Returns:
            loss: 对比损失
        """
        # 简化版：拉近同批次样本的 φ
        phi_mean = phi_batch.mean(dim=0, keepdim=True)
        loss = F.mse_loss(phi_batch, phi_mean.expand_as(phi_batch))
        return loss