import os
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 保持 dataset_factory.py 和 model.py 不变
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP

# ----------------- 🛠️ 实验环境核心配置 -----------------
DATA_DIR = r"D:\2026_04_13_output_iqa\20260413211822"
EPOCHS = 50
BATCH_SIZE = 512
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_OUTPUT_DIR = "./experiment_results"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"run_{TIMESTAMP}")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_gated_model.pth")


def save_experiment_plots(history_losses, all_gts, all_preds):
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(range(1, len(history_losses) + 1), history_losses, color='#1f77b4', linewidth=2,
             label='Balanced Multi-Task Loss')
    plt.title('Training Loss Convergence (Aligned Extremes)', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs', fontsize=11)
    plt.ylabel('Loss Value', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(6, 6), dpi=300)
    sns.regplot(x=all_gts, y=all_preds,
                scatter_kws={'alpha': 0.6, 'color': '#2ca02c', 's': 20},
                line_kws={'color': '#d62728', 'linewidth': 2, 'label': 'Fitting Line'})

    min_val, max_val = min(min(all_gts), min(all_preds)), max(max(all_gts), max(all_preds))
    plt.plot([min_val, max_val], [min_val, max_val], color='gray', linestyle='--', linewidth=1.5,
             label='Ideal Reference (y=x)')

    plt.title('Unified Target Quality: Predicted vs. Robust Pseudo-GT', fontsize=12, fontweight='bold')
    plt.xlabel('Robust Pseudo Ground-Truth (Normalized 0-1)', fontsize=11)
    plt.ylabel('Predicted Aggregate Score (Our Model)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "final_scatter_plot.png"), bbox_inches='tight')
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_loader, test_loader = get_train_test_loaders(DATA_DIR, batch_size=BATCH_SIZE)
    if train_loader is None or test_loader is None:
        return

    # 🔥 【动态量级平准先知】：从训练集里抽取真实最大最小值，执行标签级归一化与极性对齐
    print("🔄 正在执行全局伪标签量级准平化与极性对齐...")
    raw_yb_all = train_loader.dataset.Y_b
    raw_yc_all = train_loader.dataset.Y_c

    yb_min, yb_max = raw_yb_all.min(), raw_yb_all.max()
    yc_min, yc_max = raw_yc_all.min(), raw_yc_all.max()

    model = ContextAwareHeteroMLP().to(DEVICE)

    # 使用经典的可学习多任务参数自适应寻优
    log_sigma_b = nn.Parameter(torch.zeros(1, device=DEVICE, requires_grad=True))
    log_sigma_c = nn.Parameter(torch.zeros(1, device=DEVICE, requires_grad=True))

    optimizer = optim.AdamW(list(model.parameters()) + [log_sigma_b, log_sigma_c], lr=LEARNING_RATE, weight_decay=1e-4)
    mse_loss = nn.MSELoss()

    history_losses = []
    best_plcc = -1.0
    best_srcc = -1.0
    best_preds_array, best_gts_array = None, None

    print("\n🚀 启动黄金极性对齐多任务门控网络综合训练...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_yb, batch_yc in train_loader:
            batch_x = batch_x.to(DEVICE)

            # 🔥【数学极性与量级完全对齐】：
            # 1. 线性放缩低级标签至 0~1，并用 1.0 减去它，实现“数值越大、质量越好”的反转
            norm_yb = 1.0 - ((batch_yb.to(DEVICE) - yb_min) / (yb_max - yb_min + 1e-8))
            # 2. 线性放缩高级标签至 0~1，保持正向极性
            norm_yc = (batch_yc.to(DEVICE) - yc_min) / (yc_max - yc_min + 1e-8)

            pred_b, _, pred_c, _ = model(batch_x)

            # 多任务自适应均衡损失计算
            loss_dist = mse_loss(pred_b, norm_yb)
            loss_sem = mse_loss(pred_c, norm_yc)

            batch_loss = (0.5 * torch.exp(-log_sigma_b) * loss_dist + 0.5 * log_sigma_b) + \
                         (0.5 * torch.exp(-log_sigma_c) * loss_sem + 0.5 * log_sigma_c)

            optimizer.zero_grad()
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += batch_loss.item()

        avg_epoch_loss = epoch_loss / len(train_loader)
        history_losses.append(avg_epoch_loss)

        # ----------------- 🔄 测试集图像级聚合评测 -----------------
        model.eval()
        image_preds_dict = {}
        image_gts_dict = {}

        with torch.no_grad():
            w_b = 0.5 * torch.exp(-log_sigma_b).item()
            w_c = 0.5 * torch.exp(-log_sigma_c).item()
            alpha = w_b / (w_b + w_c + 1e-8)
            beta = w_c / (w_b + w_c + 1e-8)

            start_idx = 0
            for batch_x, batch_yb, batch_yc in test_loader:
                batch_x = batch_x.to(DEVICE)
                pred_b, _, pred_c, _ = model(batch_x)

                # 对测试集的输出和标签执行完全一致的极性对齐转换
                norm_test_yb = 1.0 - ((batch_yb - yb_min) / (yb_max - yb_min + 1e-8))
                norm_test_yc = (batch_yc - yc_min) / (yc_max - yc_min + 1e-8)

                final_patch_preds = (alpha * pred_b + beta * pred_c).cpu().numpy().flatten()
                final_patch_gts = (0.5 * norm_test_yb + 0.5 * norm_test_yc).numpy().flatten()

                for i in range(len(final_patch_preds)):
                    img_idx = (start_idx + i) // 100
                    if img_idx not in image_preds_dict:
                        image_preds_dict[img_idx] = []
                        image_gts_dict[img_idx] = []

                    image_preds_dict[img_idx].append(final_patch_preds[i])
                    image_gts_dict[img_idx].append(final_patch_gts[i])

                start_idx += len(batch_x)

        final_img_preds = [np.mean(image_preds_dict[k]) for k in image_preds_dict.keys()]
        final_img_gts = [np.mean(image_gts_dict[k]) for k in image_gts_dict.keys()]

        img_preds_np = np.array(final_img_preds)
        img_gts_np = np.array(final_img_gts)

        current_plcc, _ = pearsonr(img_preds_np, img_gts_np)
        current_srcc, _ = spearmanr(img_preds_np, img_gts_np)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] | Loss: {avg_epoch_loss:.4f} | 极性对齐后大图 PLCC: {current_plcc:.4f} | SRCC: {current_srcc:.4f}")

        if current_plcc > best_plcc:
            best_plcc = current_plcc
            best_srcc = current_srcc
            best_preds_array = img_preds_np
            best_gts_array = img_gts_np

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'best_plcc': best_plcc,
                'best_srcc': best_srcc,
                'scaler': train_loader.dataset.scaler
            }, MODEL_SAVE_PATH)

    print("\n" + "=" * 60)
    print(f"🥇 极性量级完美对齐多任务网络训练完成！权重存入: {MODEL_SAVE_PATH}")
    print(f"📊 纠正后的终极图像质量对比结果 ──> PLCC: {best_plcc:.4f} | SRCC: {best_srcc:.4f}")
    print("=" * 60)

    if best_plcc > 0:
        save_experiment_plots(history_losses, best_gts_array, best_preds_array)


if __name__ == '__main__':
    main()
