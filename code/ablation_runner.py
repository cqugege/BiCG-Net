import os
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

# 导入数据集和全部消融模型
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP  # 我们的完整创新版
from ablation_models import BaselinePureQualityMLP, EarlyFusionMLP

# ----------------- 🛠️ 终极实验环境配置 -----------------
DATA_DIR =  r"D:\2026_04_13_output_iqa\20260413211822"  # 请替换为您存储独立电子表格的实际本地 CSV 文件夹路径
EPOCHS = 50  # 严格与主模型保持 50 轮完全拉齐
BATCH_SIZE = 512
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 创建持久化的总消融输出目录
BASE_ABLATION_DIR = "./ablation_results"
os.makedirs(BASE_ABLATION_DIR, exist_ok=True)

# 💡 定义临时缓存目录，用于存放中途计算结果，防止断电丢失
CACHE_DIR = os.path.join(BASE_ABLATION_DIR, "ablation_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def train_single_config(model, train_loader, test_loader, config_idx, config_name, yb_min, yb_max, yc_min, yc_max):
    """全自动跑单组配置的训练和评测"""
    cache_file = os.path.join(CACHE_DIR, f"temporary_config_{config_idx}.npz")

    # 🛡️ 【断点续训核心防线】：启动时优先检测是否存在当前Config的临时固化缓存
    if os.path.exists(cache_file):
        print(f"⌛ [断点恢复机制触发] 成功检测到 Config {config_idx} 的历史计算留存！正在直接秒读数据，跳过重复训练...")
        data = np.load(cache_file)
        return list(data['plcc_history']), float(data['final_plcc']), float(data['final_srcc'])

    log_sigma_b = nn.Parameter(torch.zeros(1, device=DEVICE, requires_grad=True))
    log_sigma_c = nn.Parameter(torch.zeros(1, device=DEVICE, requires_grad=True))

    optimizer = optim.AdamW(list(model.parameters()) + [log_sigma_b, log_sigma_c], lr=LEARNING_RATE, weight_decay=1e-4)
    mse_loss = nn.MSELoss()

    plcc_history = []
    final_plcc, final_srcc = 0.0, 0.0

    for epoch in range(EPOCHS):
        model.train()
        for batch_x, batch_yb, batch_yc in train_loader:
            batch_x = batch_x.to(DEVICE)

            if "Proposed" in config_name:
                norm_yb = 1.0 - ((batch_yb.to(DEVICE) - yb_min) / (yb_max - yb_min + 1e-8))
                norm_yc = (batch_yc.to(DEVICE) - yc_min) / (yc_max - yc_min + 1e-8)
            else:
                norm_yb = batch_yb.to(DEVICE)
                norm_yc = batch_yc.to(DEVICE)

            outputs = model(batch_x)
            if len(outputs) == 4:
                pred_b, _, pred_c, _ = outputs
            else:
                pred_b, pred_c = outputs

            batch_loss = (0.5 * torch.exp(-log_sigma_b) * mse_loss(pred_b, norm_yb) + 0.5 * log_sigma_b) + \
                         (0.5 * torch.exp(-log_sigma_c) * mse_loss(pred_c, norm_yc) + 0.5 * log_sigma_c)

            optimizer.zero_grad()
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # 测试集评测
        model.eval()
        image_preds_dict, image_gts_dict = {}, {}
        with torch.no_grad():
            w_b = 0.5 * torch.exp(-log_sigma_b).item()
            w_c = 0.5 * torch.exp(-log_sigma_c).item()
            alpha, beta = w_b / (w_b + w_c + 1e-8), w_c / (w_b + w_c + 1e-8)

            start_idx = 0
            for batch_x, batch_yb, batch_yc in test_loader:
                batch_x = batch_x.to(DEVICE)
                outputs = model(batch_x)
                if len(outputs) == 4:
                    pred_b, _, pred_c, _ = outputs
                else:
                    pred_b, pred_c = outputs

                if "Proposed" in config_name:
                    norm_test_yb = 1.0 - ((batch_yb - yb_min) / (yb_max - yb_min + 1e-8))
                    norm_test_yc = (batch_yc - yc_min) / (yc_max - yc_min + 1e-8)
                else:
                    norm_test_yb = batch_yb
                    norm_test_yc = batch_yc

                final_patch_preds = (alpha * pred_b + beta * pred_c).cpu().numpy().flatten()
                final_patch_gts = (0.5 * norm_test_yb + 0.5 * norm_test_yc).numpy().flatten()

                for i in range(len(final_patch_preds)):
                    img_idx = (start_idx + i) // 100
                    if img_idx not in image_preds_dict:
                        image_preds_dict[img_idx], image_gts_dict[img_idx] = [], []
                    image_preds_dict[img_idx].append(final_patch_preds[i])
                    image_gts_dict[img_idx].append(final_patch_gts[i])
                start_idx += len(batch_x)

        final_img_preds = [np.mean(image_preds_dict[k]) for k in image_preds_dict.keys()]
        final_img_gts = [np.mean(image_gts_dict[k]) for k in image_gts_dict.keys()]

        current_plcc, _ = pearsonr(final_img_preds, final_img_gts)
        current_srcc, _ = spearmanr(final_img_preds, final_img_gts)
        plcc_history.append(current_plcc)

        print(f"   [Config {config_idx}] Epoch [{epoch + 1:>2}/{EPOCHS}] -> Test PLCC: {current_plcc:.4f}")

        if (epoch + 1) == EPOCHS:
            final_plcc = current_plcc
            final_srcc = current_srcc

    # 🛡️ 【中途持久化备份】：单组配置一跑完，立刻将指标阵列写入本地硬盘，防止断电
    np.savez(cache_file, plcc_history=plcc_history, final_plcc=final_plcc, final_srcc=final_srcc)
    print(f"✅ {config_name} 运行完毕且已中途固化备份 | 收敛 PLCC: {final_plcc:.4f} | 收敛 SRCC: {final_srcc:.4f}")
    return plcc_history, final_plcc, final_srcc


def main():
    train_loader, test_loader = get_train_test_loaders(DATA_DIR, batch_size=BATCH_SIZE)
    if train_loader is None or test_loader is None:
        return

    raw_yb_all, raw_yc_all = train_loader.dataset.Y_b, train_loader.dataset.Y_c
    yb_min, yb_max = raw_yb_all.min(), raw_yb_all.max()
    yc_min, yc_max = raw_yc_all.min(), raw_yc_all.max()

    # 🔥 【语法解包Bug修正】：重新规范元组列表定义，与后文的循环完美匹配
    configs_list = [
        ("1. Pure Quality (No Polarity-Spatial)", BaselinePureQualityMLP().to(DEVICE)),
        ("2. Early Fusion (No Gating-Polarity)", EarlyFusionMLP().to(DEVICE)),
        ("3. Proposed Gated-MLP (Full Method)", ContextAwareHeteroMLP().to(DEVICE))
    ]

    results_history = {}
    table_data = []

    print("🎬 启动[全自动50轮拉齐 + 智能断点中途防丢失]消融流水线...")

    # 动态索引循环处理
    for idx, (name, model) in enumerate(configs_list):
        config_id = idx + 1
        print(f"\n▶️ 正在处理配置 Slot {config_id}: {name} ...")
        history, f_plcc, f_srcc = train_single_config(
            model, train_loader, test_loader, config_id, name, yb_min, yb_max, yc_min, yc_max
        )
        results_history[name] = history
        table_data.append({"Framework Configuration": name, "PLCC": f"{f_plcc:.4f}", "SRCC": f"{f_srcc:.4f}"})

    # ==================== 📊 自适应消融对比折线图 (解决解包错误) ====================
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(8.5, 5), dpi=300)
    colors = ['#aec7e8', '#ffbb78', '#d62728']
    markers = ['o', 's', '^']

    all_plcc_values = []
    for name, _ in configs_list:
        all_plcc_values.extend(results_history[name])
    min_plcc_global = min(all_plcc_values)
    max_plcc_global = max(all_plcc_values)

    # 🔥 精准修复：使用完全一致的解包语法遍历 configs_list 绘制曲线
    for idx, (name, _) in enumerate(configs_list):
        hist = results_history[name]
        plt.plot(range(1, EPOCHS + 1), hist, label=name, color=colors[idx],
                 linewidth=2.5, marker=markers[idx], markevery=5)

    optimal_loc = 'center left' if min_plcc_global < 0 else 'lower left'
    plt.ylim(min_plcc_global - 0.15, max_plcc_global + 0.05)
    plt.legend(fontsize=9, loc=optimal_loc, frameon=True, facecolor='white',
               edgecolor='#e0e0e0', framealpha=0.9, shadow=False)

    plt.title('Ablation Study: Convergence Comparison on Test Set', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=11)
    plt.ylabel('Image-level PLCC Score', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # 动态为最终大图和CSV打上安全的时间戳标记
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_DIR = os.path.join(BASE_ABLATION_DIR, f"run_{TIMESTAMP}")
    os.makedirs(RUN_DIR, exist_ok=True)

    PLOT_SAVE_PATH = os.path.join(RUN_DIR, "ablation_convergence_comparison.png")
    CSV_SAVE_PATH = os.path.join(RUN_DIR, "ablation_metrics_summary.csv")

    plt.savefig(PLOT_SAVE_PATH, bbox_inches='tight')
    plt.close()

    # ==================== 📝 持久化写入 CSV 格式文件 ====================
    df_metrics = pd.DataFrame(table_data)
    df_metrics.to_csv(CSV_SAVE_PATH, index=False, encoding='utf-8')

    print("\n" + "=" * 23 + f" 📝 论文标准消融实验结果表格 (集成版本: run_{TIMESTAMP}) " + "=" * 23)
    print(df_metrics.to_string(index=False))
    print("=" * 96)

    # 🛡️ 【大获全胜，销毁临时缓存】：只有当全量持久化成功后，才自动清空防丢失区
    for idx in range(len(configs_list)):
        t_file = os.path.join(CACHE_DIR, f"temporary_config_{idx + 1}.npz")
        if os.path.exists(t_file):
            os.remove(t_file)

    print(f"🎉 论文消融指标已安全持久化写入 CSV 文件: {CSV_SAVE_PATH}")
    print(f"🎉 论文自适应避让折线图已成功渲染保存为 PNG: {PLOT_SAVE_PATH}")


if __name__ == '__main__':
    main()
