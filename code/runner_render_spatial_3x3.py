import os
import glob
import numpy as np
import pandas as pd
from datetime import datetime

# ----------------- 🛠️ 实验环境与物理路径精准对齐 -----------------
DATA_DIR = r"D:\2026_04_13_output_iqa\20260413211822"
BASE_OUTPUT_DIR = "./spatial_visualization_results"
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# 💡 定义空间可视化的专属数据缓存区
CACHE_DIR = os.path.join(BASE_OUTPUT_DIR, "spatial_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_NPZ_PATH = os.path.join(CACHE_DIR, "live_spatial_bins_data.npz")


def main():
    print("🎬 启动 [第二篇论文：空间多样性扫描解耦] 数值引擎...")
    file_pattern = os.path.join(DATA_DIR, "*.csv")
    all_files = sorted(glob.glob(file_pattern))
    if len(all_files) == 0:
        print(f"⚠️ 错误：未在 DATA_DIR 探测到 CSV 资产。")
        return

    flat_data_list = []
    print("⏳ 正在雷达扫描 2816 张图像的空间拓扑重心，计算网格偏离度...")

    for path in all_files:
        try:
            df = pd.read_csv(path)
            df['id'] = df['id'].astype(str).str.strip()
            min_row = df[df['id'].isin(['min', 'MIN'])]
            max_row = df[df['id'].isin(['max', 'MAX'])]
            if min_row.empty or max_row.empty:
                continue

            max_w = max(1.0, float(max_row['x2'].iloc[0]))
            max_h = max(1.0, float(max_row['y2'].iloc[0]))
            bfinal_box = [float(min_row['x1'].iloc[0]), float(min_row['y1'].iloc[0]),
                          float(min_row['x2'].iloc[0]), float(min_row['y2'].iloc[0])]

            center_x = ((bfinal_box[0] + bfinal_box[2]) / 2.0) / max_w
            center_y = ((bfinal_box[1] + bfinal_box[3]) / 2.0) / max_h

            flat_data_list.append({
                "path": path, "max_w": max_w, "max_h": max_h,
                "bx1": bfinal_box[0], "by1": bfinal_box[1], "bx2": bfinal_box[2], "by2": bfinal_box[3],
                "cx": center_x, "cy": center_y
            })
        except Exception:
            continue

    # 执行 3x3 空间规律性卡死抽样
    selected_paths = []
    selected_metrics = []

    for r in range(3):
        for c in range(3):
            best_candidate = None
            min_dist = float('inf')
            target_cx = c * 0.33 + 0.16
            target_cy = r * 0.33 + 0.16

            for item in flat_data_list:
                dist = (item["cx"] - target_cx) ** 2 + (item["cy"] - target_cy) ** 2
                if dist < min_dist:
                    min_dist = dist
                    best_candidate = item

            if best_candidate is not None:
                selected_paths.append(best_candidate["path"])
                selected_metrics.append([
                    best_candidate["max_w"], best_candidate["max_h"],
                    best_candidate["bx1"], best_candidate["by1"], best_candidate["bx2"], best_candidate["by2"],
                    best_candidate["cx"], best_candidate["cy"]
                ])

    # 强制将 9 张图的物理位置信息固化打包存入硬盘缓存
    np.savez(CACHE_NPZ_PATH, paths=selected_paths, metrics=np.array(selected_metrics))
    print("✅ 空间拓扑分流计算结束！9张代表性大图的路径与几何指纹已安全锁定入缓存。")


if __name__ == '__main__':
    main()
