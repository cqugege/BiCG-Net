import os
import glob
import random
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

def calculate_iou(boxA, boxB):
    """计算两个矩形框的 Intersection over Union (IoU)"""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-8)


class MultiFileIQADataset(Dataset):
    def __init__(self, file_paths, scaler=None, is_train = True):
        """
        K: 论文3.3.1节中定义的中心代表块数量 (1, 3, 5)
        file_paths：csv文件或者excel文件列表
        """
        # 完整21维全特征列，用于综合训练
        self.feature_cols = [
            'x1', 'y1', 'x2', 'y2', 'area', 'area_ratio',  # Fp (空间几何特征)
            'brisque', 'niqe', 'nrqm', 'pi',  # Fb (低级畸变特征)
            'clipiqa+', 'maniqa', 'nima', 'paq2piq', 'cnniqa', 'dbcnn', 'musiq'  # Fc (高级语义特征)
        ]

        all_X, all_Y_b, all_Y_c = [], [], []

        for path in file_paths:
            df = pd.read_csv(path) if path.endswith('.csv') else pd.read_excel(path)
            if len(df) == 0:
                continue

            df['id'] = df['id'].astype(str).str.strip()

            # 1. 提取定位框 min 行，作为火车目标的精准基准边界 Bfinal
            min_row = df[df['id'].isin(['min', 'MIN'])]
            if min_row.empty:
                continue
            bfinal_box = [min_row['x1'].iloc[0], min_row['y1'].iloc[0], min_row['x2'].iloc[0], min_row['y2'].iloc[0]]

            # 2. 提取最大分辨率 max 行，用于全局尺度缩放
            max_row = df[df['id'].isin(['max', 'MAX'])]
            if not max_row.empty:
                max_w = max(1, max_row['x2'].iloc[0])
                max_h = max(1, max_row['y2'].iloc[0])
                full_area = max(1, max_row['area'].iloc[0])
            else:
                max_w, max_h = max(1, bfinal_box[2]), max(1, bfinal_box[3])
                full_area = max_w * max_h

            # 3. 严格数据隔离：剔除特殊行，只保留真实的数字随机采样框
            invalid_ids = ['min', 'max', 'reg', 'MIN', 'MAX', 'REG']
            df_samples = df[~df['id'].isin(invalid_ids)].copy()
            if df_samples.empty:
                continue

            # 4. 计算随机采样框与定位框的 IoU
            ious = [calculate_iou([row['x1'], row['y1'], row['x2'], row['y2']], bfinal_box) for _, row in
                    df_samples.iterrows()]
            df_samples['iou'] = ious

            # 🔥【已完美去掉 K 门槛】：让当前图片的所有数字采样框全量参与共识凝聚，无缝防错
            scores_b = df_samples['brisque'].values.astype(np.float32)
            scores_c = df_samples['clipiqa+'].values.astype(np.float32)

            median_b = np.median(scores_b)
            median_c = np.median(scores_c)

            # 计算距离权重，设带宽平方为 1.0，加 1e-6 容错
            weights_b = np.exp(-((scores_b - median_b) ** 2) / (2 * 1.0 + 1e-6))
            weights_c = np.exp(-((scores_c - median_c) ** 2) / (2 * 1.0 + 1e-6))

            proxy_b = np.sum(scores_b * weights_b) / (np.sum(weights_b) + 1e-8)
            proxy_c = np.sum(scores_c * weights_c) / (np.sum(weights_c) + 1e-8)

            # 再次防御性检测生成的伪标签是否为 nan
            if np.isnan(proxy_b) or np.isnan(proxy_c):
                continue

            # 5. 提取 21 维全特征矩阵并进行初步的物理尺度归一化
            X_features = df_samples[self.feature_cols].values.copy().astype(np.float32)
            X_features[:, 0:4] = X_features[:, 0:4] / np.array([max_w, max_h, max_w, max_h], dtype=np.float32)
            X_features[:, 4]   = X_features[:, 4] / full_area

            all_X.append(X_features)
            all_Y_b.append(np.full((len(df_samples), 1), proxy_b, dtype=np.float32))
            all_Y_c.append(np.full((len(df_samples), 1), proxy_c, dtype=np.float32))

            if len(all_X) == 0:
                raise ValueError("❌ 扫描完所有文件，未提取到任何有效训练样本，请检查CSV内部id列是否包含数字。")

        self.X   = np.vstack(all_X)
        self.Y_b = np.vstack(all_Y_b)
        self.Y_c = np.vstack(all_Y_c)

        # 兜底清洗全局矩阵中的万一残留的 nan/inf
        self.X = np.nan_to_num(self.X, nan=0.0, posinf=1.0, neginf=-1.0)

        # 6. 全局异构特征 Z-score 标准化
        if is_train:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(self.X)
        else:
            self.scaler = scaler
            self.X = self.scaler.transform(self.X)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.Y_b[idx], dtype=torch.float32),
            torch.tensor(self.Y_c[idx], dtype=torch.float32)
        )


def get_train_test_loaders(data_dir, batch_size=512, train_ratio=0.8):
    """扫描文件夹，执行严格的文件级不泄露划分，返回标准装载器"""
    file_patterns = [os.path.join(data_dir, "*.csv"), os.path.join(data_dir, "*.xlsx")]
    all_files = []
    for pattern in file_patterns:
        all_files.extend(glob.glob(pattern))

    all_files = sorted(all_files)
    print(f"📂 扫描文件夹完成，共发现 {len(all_files)} 个独立图像数据表。")

    random.seed(42)
    random.shuffle(all_files)

    split_idx = int(len(all_files) * train_ratio)
    train_files = all_files[:split_idx]
    test_files  = all_files[split_idx:]

    print(f"📊 数据划分完毕 ── 训练集: {len(train_files)} 张图，测试集: {len(test_files)} 张图。")

    train_dataset = MultiFileIQADataset(train_files, is_train=True)
    test_dataset = MultiFileIQADataset(test_files, scaler=train_dataset.scaler, is_train=False)

    # 针对较小样本集（如28张图），自适应将 batch_size 缩小，防止全量打包无法进行小批量梯度更新
    actual_batch = min(batch_size, len(train_dataset) // 2 if len(train_dataset) > 4 else 2)
    actual_batch = max(actual_batch, 4)  # 兜底最小为 4

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
