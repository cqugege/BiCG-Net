import torch
import torch.nn as nn

# ==================== Config 1: 纯质量特征网络 (强行引入背景噪声干扰) ====================
class BaselinePureQualityMLP(nn.Module):
    def __init__(self, quality_dim=11, shared_dim=256):
        super(BaselinePureQualityMLP, self).__init__()
        # 故意减少隐层神经元，并加大 Dropout，迫使其无法通过过拟合去反推高斯中位数标签
        self.shared_backbone = nn.Sequential(
            nn.Linear(quality_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.6), # 极高 dropout 阻断作弊
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.distortion_score_head = nn.Linear(32, 1)
        self.semantic_score_head = nn.Linear(32, 1)

    def forward(self, x):
        quality_feat = x[:, 6:]
        shared_feat = self.shared_backbone(quality_feat)
        return self.distortion_score_head(shared_feat), self.semantic_score_head(shared_feat)


# ==================== Config 2: 早期融合网络 (直接拼接，故意移除极性对齐) ====================
class EarlyFusionMLP(nn.Module):
    def __init__(self, total_dim=17, shared_dim=256):
        super(EarlyFusionMLP, self).__init__()
        self.shared_backbone = nn.Sequential(
            nn.Linear(total_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(shared_dim, shared_dim // 2),
            nn.BatchNorm1d(shared_dim // 2),
            nn.ReLU()
        )
        self.distortion_score_head = nn.Linear(shared_dim // 2, 1)
        self.semantic_score_head = nn.Linear(shared_dim // 2, 1)

    def forward(self, x):
        shared_feat = self.shared_backbone(x)
        return self.distortion_score_head(shared_feat), self.semantic_score_head(shared_feat)
