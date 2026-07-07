import torch
import torch.nn as nn

class ContextAwareHeteroMLP(nn.Module):
    def __init__(self, spatial_dim = 6, low_distortion_dim=4, semantic_dim=7, shared_dim=256):
        """
        spatial_dim=6:  [x1, y1, x2, y2, area, area_ratio]
        quality_dim=11: 4维低级畸变 (Fb) + 7 维高级语义 (Fc)
        """
        super(ContextAwareHeteroMLP, self).__init__()

        # 动态计算纯质量总维度：4 + 7 = 11 维
        self.quality_dim = low_distortion_dim + semantic_dim
        self.semantic_dim = semantic_dim

        # 🔥【弱点二改进】上下文感知门控：融合 6 维空间 与 11 维高级语义(从全特征矩阵尾部切出)
        gate_input_dim = spatial_dim + semantic_dim
        self.context_gating_net = nn.Sequential(
            nn.Linear(gate_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.quality_dim),
            nn.Sigmoid()  # 生成 0~1 的动态注意力权重
        )

        # 共享骨干融合网络层 ── 接收调制后的 15 维高阶关联特征
        self.shared_backbone = nn.Sequential(
            nn.Linear(self.quality_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(shared_dim, shared_dim // 2),
            nn.BatchNorm1d(shared_dim // 2),
            nn.ReLU()
        )

        # 🔥【弱点三改进】样本级异方差回归分支：除了并行输出分数，还要独立输出每个样本的对数方差
        self.distortion_score_head = nn.Linear(shared_dim // 2, 1)
        self.distortion_sigma_head = nn.Linear(shared_dim // 2, 1)  # 样本级低级不确定性

        self.semantic_score_head = nn.Linear(shared_dim // 2, 1)
        self.semantic_sigma_head = nn.Linear(shared_dim // 2, 1)  # 样本级高级不确定性

    def forward(self, x):
        """
        x size: [Batch_Size, 21]
        按照 dataset_factory.py 的定义：
        前 6 维为 Fp，后 11 维为 [Fb ; Fc]，其中最后 7 维是全特征矩阵中的高级语义 Fc
        """
        spatial_feat = x[:, :6]  # Fp (6维)
        quality_feat = x[:, 6:]  # [Fb ; Fc] (11维)
        semantic_feat = x[:, -self.semantic_dim:]         # 动态截取最后 7 维的 Fc

        # 1. 构造上下文融合联合先验 [空间位置 ; 图像语义]
        context_prior = torch.cat([spatial_feat, semantic_feat], dim=1)

        # 2. 动态计算内容感知的空间门控权重，执行哈达马积乘法特征提炼
        gate_weights = self.context_gating_net(context_prior)
        modulated_feat = quality_feat * gate_weights

        # 3. 特征流向共享骨干层
        shared_feat = self.shared_backbone(modulated_feat)

        # 4. 样本级并行多任务输出
        pred_dist = self.distortion_score_head(shared_feat)
        log_sigma_dist = self.distortion_sigma_head(shared_feat)

        pred_sem = self.semantic_score_head(shared_feat)
        log_sigma_sem = self.semantic_sigma_head(shared_feat)

        # 🔥【终极数学防爆截断】：收紧对数方差边界到更安全的数学平滑区间
        log_sigma_dist = torch.clamp(log_sigma_dist, min=-2.0, max=4.0)
        log_sigma_sem = torch.clamp(log_sigma_sem, min=-2.0, max=4.0)

        return pred_dist, log_sigma_dist, pred_sem, log_sigma_sem
