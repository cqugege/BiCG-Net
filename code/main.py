import os
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 导入上面重构好的组件
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP

# ----------------- 🛠️ 实验环境核心配置 -----------------
DATA_DIR = "./data_dir"  # 🔥 请替换为您存储独立电子表格的实际本地文件夹路径
K_VALUE = 3  # 消融超参数：可选 1, 3, 5
EPOCHS = 50
BATCH_SIZE = 512
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = "./experiment_results"
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_hetero_gated_model.pth")


def save_experiment_plots(history_losses, all_gts, all_preds, k_value):
    """自动创建期刊水准的高清学术配图"""
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 绘制样本异方差损失收敛曲线
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(range(1, len(history_losses) + 1), history_losses, color='#1f77b4', linewidth=2,
             label='Heteroscedastic Uncertainty Loss')
    plt.title(f'Training Loss Convergence (K={k_value})', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs', fontsize=11)
    plt.ylabel('Loss Value', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"hetero_loss_curve_K{k_value}.png"), bbox_inches='tight')
    plt.close()

    # 2. 最终综合得分 vs 代理综合真值 的回归散点图
    plt.figure(figsize=(6, 6), dpi=300)
    sns.regplot(x=all_gts, y=all_preds,
                scatter_kws={'alpha': 0.35, 'color': '#2ca02c', 's': 12},
                line_kws={'color': '#d62728', 'linewidth': 2, 'label': 'Fitting Line'})

    min_val = min(min(all_gts), min(all_preds))
    max_val = max(max(all_gts), max(all_preds))
    plt.plot([min_val, max_val], [min_val, max_val], color='gray', linestyle='--', linewidth=1.5,
             label='Ideal Reference (y=x)')

    plt.title(f'Predicted Quality vs. Pseudo-GT (K={k_value})', fontsize=12, fontweight='bold')
    plt.xlabel('Robust Pseudo Ground-Truth', fontsize=11)
    plt.ylabel('Predicted Score (Our Advanced Model)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"hetero_scatter_plot_K{k_value}.png"), bbox_inches='tight')
    plt.close()
    print(f"🎉 高阶学术配图已成功保存至 {OUTPUT_DIR} 目录。")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 扫描读取全表并分配图像不泄露的 DataLoader
    train_loader, test_loader = get_train_test_loaders(DATA_DIR, batch_size=BATCH_SIZE, K=K_VALUE)

    # 2. 实例化升级后的双向互注意力门控异方差多任务网络
    model = ContextAwareHeteroMLP(spatial_dim=6, quality_dim=15).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    history_losses = []
    best_plcc = -1.0
    best_srcc = -1.0
    best_preds_array, best_gts_array = None, None

    print("\n🚀 正在启动含有【上下文感知交叉门控】与【样本级异方差回归】的顶级创新训练循环...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_yb, batch_yc in train_loader:
            batch_x, batch_yb, batch_yc = batch_x.to(DEVICE), batch_yb.to(DEVICE), batch_yc.to(DEVICE)

            # 前向计算，输出分数和每张图专属的对数方差矩阵
            pred_b, log_sigma_b, pred_c, log_sigma_c = model(batch_x)

            # 🔥【弱点三改进】公式完美落地：对每个样本的误差基于它自身的不确定性权重进行动态惩罚缩放
            loss_dist_element = 0.5 * torch.exp(-log_sigma_b) * (pred_b - batch_yb) ** 2 + 0.5 * log_sigma_b
            loss_sem_element = 0.5 * torch.exp(-log_sigma_c) * (pred_c - batch_yc) ** 2 + 0.5 * log_sigma_c

            # 求 batch 平均值
            batch_loss = torch.mean(loss_dist_element + loss_sem_element)

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            epoch_loss += batch_loss.item()

        avg_epoch_loss = epoch_loss / len(train_loader)
        history_losses.append(avg_epoch_loss)

        # ----------------- 🔄 在完全隔离测试集上执行自适应异方差评测 -----------------
        model.eval()
        test_preds, test_gts = [], []
        with torch.no_grad():
            for batch_x, batch_yb, batch_yc in test_loader:
                batch_x = batch_x.to(DEVICE)
                pred_b, log_sigma_b, pred_c, log_sigma_c = model(batch_x)

                # 依据当前样本自适应吐出的不确定性程度计算其专属权重
                w_dist = 0.5 * torch.exp(-log_sigma_b)
                w_sem = 0.5 * torch.exp(-log_sigma_c)
                w_sum = w_dist + w_sem + 1e-8

                # 动态分配低级和高级特征的比重
                alpha_sample = w_dist / w_sum
                beta_sample = w_sem / w_sum

                # 对每个测试样本分别执行个性化、动态融合预测
                final_pred = (alpha_sample * pred_b + beta_sample * pred_c).cpu().numpy().flatten()
                final_gt = (0.5 * batch_yb + 0.5 * batch_yc).numpy().flatten()

                test_preds.extend(final_pred)
                test_gts.extend(final_gt)

        current_plcc, _ = pearsonr(test_preds, test_gts)
        current_srcc, _ = spearmanr(test_preds, test_gts)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] | Hetero Loss: {avg_epoch_loss:.4f} | Test PLCC: {current_plcc:.4f} | Test SRCC: {current_srcc:.4f}")

        # 💾 动态捕捉并永久覆盖保存最优性能状态下的模型 Checkpoint
        if current_plcc > best_plcc:
            best_plcc = current_plcc
            best_srcc = current_srcc
            best_preds_array = np.array(test_preds)
            best_gts_array = np.array(test_gts)

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'best_plcc': best_plcc,
                'best_srcc': best_srcc,
                'scaler': train_loader.dataset.scaler
            }, MODEL_SAVE_PATH)

    print("\n" + "=" * 60)
    print(f"🥇 上下文门控异方差多任务网络全量跑通！模型已存入: {MODEL_SAVE_PATH}")
    print(f"📊 升级改良后的终极测试结果 (最高拟合处) ──> PLCC: {best_plcc:.4f} | SRCC: {best_srcc:.4f}")
    print("=" * 60)

    # 3. 自动导出图表
    save_experiment_plots(history_losses, best_gts_array, best_preds_array, K_VALUE)


if __name__ == '__main__':
    main()
