import os
import glob
import torch
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP

DATA_DIR = r"D:\2026_04_13_output_iqa\20260413211822"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 💡 【核心改进】：创建带有精确运行时间戳的独立消融输出文件夹
BASE_OUTPUT_DIR = "./contribution_results"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"contribution_run_{TIMESTAMP}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 动态绑定表格数据 CSV 与图像 PNG 的最终保存路径
CSV_SAVE_PATH = os.path.join(OUTPUT_DIR, "feature_importance_summary.csv")
PLOT_SAVE_PATH = os.path.join(OUTPUT_DIR, "feature_importance_bar.png")


def glob_best_model_path():
    """全自动精确检索主程序跑出的最新时间戳下的最佳pth权重文件"""
    paths = sorted(glob.glob("./experiment_results/run_*/best_gated_model.pth"))
    return paths[-1] if len(paths) > 0 else "none"


def get_baseline_plcc(model, loader, yb_min, yb_max, yc_min, yc_max):
    img_preds, img_gts = {}, {}
    start_idx = 0
    with torch.no_grad():
        for batch_x, batch_yb, batch_yc in loader:
            batch_x = batch_x.to(DEVICE)
            pred_b, _, pred_c, _ = model(batch_x)

            norm_test_yb = 1.0 - ((batch_yb - yb_min) / (yb_max - yb_min + 1e-8))
            norm_test_yc = (batch_yc - yc_min) / (yc_max - yc_min + 1e-8)

            preds = (0.5 * pred_b + 0.5 * pred_c).cpu().numpy().flatten()
            gts = (0.5 * norm_test_yb + 0.5 * norm_test_yc).numpy().flatten()

            for i in range(len(preds)):
                idx = (start_idx + i) // 100
                if idx not in img_preds: img_preds[idx], img_gts[idx] = [], []
                img_preds[idx].append(preds[i])
                img_gts[idx].append(gts[i])
            start_idx += len(batch_x)

    final_preds = [np.mean(img_preds[k]) for k in img_preds.keys()]
    final_gts = [np.mean(img_gts[k]) for k in img_gts.keys()]
    plcc, _ = pearsonr(final_preds, final_gts)
    return plcc


def test_with_permutation(model, loader, target_col_idx, yb_min, yb_max, yc_min, yc_max):
    img_preds, img_gts = {}, {}
    start_idx = 0
    with torch.no_grad():
        for batch_x, batch_yb, batch_yc in loader:
            perturbed_x = batch_x.clone()
            perm_indices = torch.randperm(len(perturbed_x))
            perturbed_x[:, target_col_idx] = perturbed_x[perm_indices, target_col_idx]

            perturbed_x = perturbed_x.to(DEVICE)
            pred_b, _, pred_c, _ = model(perturbed_x)

            norm_test_yb = 1.0 - ((batch_yb - yb_min) / (yb_max - yb_min + 1e-8))
            norm_test_yc = (batch_yc - yc_min) / (yc_max - yc_min + 1e-8)

            preds = (0.5 * pred_b + 0.5 * pred_c).cpu().numpy().flatten()
            gts = (0.5 * norm_test_yb + 0.5 * norm_test_yc).numpy().flatten()

            for i in range(len(preds)):
                idx = (start_idx + i) // 100
                if idx not in img_preds: img_preds[idx], img_gts[idx] = [], []
                img_preds[idx].append(preds[i])
                img_gts[idx].append(gts[i])
            start_idx += len(batch_x)

    final_preds = [np.mean(img_preds[k]) for k in img_preds.keys()]
    final_gts = [np.mean(img_gts[k]) for k in img_gts.keys()]
    plcc, _ = pearsonr(final_preds, final_gts)
    return plcc


def main():
    print(f"🎬 启动 [实验三：17维特征置换重要性] 流水线... [输出子目录: contribution_run_{TIMESTAMP}]")
    train_loader, test_loader = get_train_test_loaders(DATA_DIR, batch_size=512)

    feature_names = [
        'x1', 'y1', 'x2', 'y2', 'area', 'area_ratio',
        'brisque', 'niqe', 'nrqm', 'pi',
        'clipiqa+', 'maniqa', 'nima', 'paq2piq', 'cnniqa', 'dbcnn', 'musiq'
    ]

    raw_yb, raw_yc = train_loader.dataset.Y_b, train_loader.dataset.Y_c
    yb_min, yb_max = raw_yb.min(), raw_yb.max()
    yc_min, yc_max = raw_yc.min(), raw_yc.max()

    best_path = glob_best_model_path()
    model = ContextAwareHeteroMLP().to(DEVICE)
    if os.path.exists(best_path):
        print(f"📂 成功加载历史最优权重Checkpoint进行特征审查: {best_path}")
        model.load_state_dict(torch.load(best_path, map_location=DEVICE)['model_state_dict'])
    model.eval()

    base_plcc = get_baseline_plcc(model, test_loader, yb_min, yb_max, yc_min, yc_max)
    print(f"📊 基础大图测试集未扰动 PLCC = {base_plcc:.4f}")

    table_rows = []
    feature_drops = []

    for col_idx, name in enumerate(feature_names):
        dropped_plcc = test_with_permutation(model, test_loader, col_idx, yb_min, yb_max, yc_min, yc_max)
        importance = max(0.0, base_plcc - dropped_plcc)
        feature_drops.append(importance)

        table_rows.append({
            "Feature Name": name,
            "Perturbed PLCC": f"{dropped_plcc:.4f}",
            "Contribution Value (PLCC Drop)": f"{importance:.4f}"
        })
        print(f"   [置换审查] 打乱 <{name:<9}> -> 性能跌至: {dropped_plcc:.4f} | 贡献跌幅: {importance:.4f}")

    # 5. 🔥 【数据落地一】：将17维置换评估表格写入当前时间戳文件夹下的 CSV 文件
    df_importance = pd.DataFrame(table_rows)
    df_importance.to_csv(CSV_SAVE_PATH, index=False, encoding='utf-8')

    # 6. 📊 【数据落地二】：自动渲染高水准学术插图，安全保存至当前时间戳文件夹
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(9, 6), dpi=300)

    indices = np.argsort(feature_drops)
    sorted_names = [feature_names[i] for i in indices]
    sorted_drops = [feature_drops[i] for i in indices]

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(feature_names)))
    plt.barh(range(len(feature_names)), sorted_drops, color=colors, edgecolor='#7f7f7f', height=0.6)
    plt.yticks(range(len(feature_names)), sorted_names, fontsize=10)
    plt.xlabel('Permutation Importance Feature Score (PLCC Drop Value)', fontsize=11)
    plt.title('Feature Contribution and Interpretability Analysis via BCA-Net', fontsize=12, fontweight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()

    # 固化图像资产到 PNG 文件
    plt.savefig(PLOT_SAVE_PATH, bbox_inches='tight')
    plt.close()

    print("\n" + "=" * 23 + f" 📝 论文标准特征重要性评测结果 (已完成全量固化) " + "=" * 23)
    print(df_importance.to_string(index=False))
    print("=" * 92)
    print(f"🎉 特征置换贡献分析表已写入 CSV 文件: {CSV_SAVE_PATH}")
    print(f"🎉 特征可解释性渐变横向条形图已保存为 PNG 图像: {PLOT_SAVE_PATH}")


if __name__ == '__main__':
    main()
