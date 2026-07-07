import os
import numpy as np
import pandas as pd
import matplotlib

# ⚙️ 强行指定交互式 GUI 后端（TkAgg），确保弹出的柱状图支持鼠标自由拖拽图例位置
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from datetime import datetime

BASE_BENCHMARK_DIR = "./main_benchmark_results"
CACHE_DIR = os.path.join(BASE_BENCHMARK_DIR, "benchmark_cache")

METRICS_CSV_PATH = os.path.join(CACHE_DIR, "live_benchmark_metrics.csv")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_BENCHMARK_DIR, f"benchmark_run_{TIMESTAMP}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BENCHMARK_CSV_PATH = os.path.join(OUTPUT_DIR, "benchmark_metrics_summary.csv")
BAR_PLOT_SAVE_PATH = os.path.join(OUTPUT_DIR, "benchmark_plcc_comparison_bar.png")


def main():
    if not os.path.exists(METRICS_CSV_PATH):
        print("⚠️ 错误：未检测到数值缓存，请优先运行数值计算引擎：runner_main_benchmark.py")
        return

    print(f"🎨 [23柱色彩拉齐版] 正在读取 CSV 活数据，渲染高内聚莫兰迪渐变图表... [run_{TIMESTAMP}]")
    df_metrics = pd.read_csv(METRICS_CSV_PATH)

    # 固化复制最终结果总表，作为论文 Table I 资产
    df_metrics.to_csv(BENCHMARK_CSV_PATH, index=False, encoding='utf-8')

    raw_labels = df_metrics["Quality Framework Evaluation Scheme"].tolist()
    raw_plccs = df_metrics["Test PLCC"].astype(float).tolist()

    visual_labels, visual_plccs = [], []
    for i in range(len(raw_labels)):
        name, val = raw_labels[i], raw_plccs[i]
        if "Proposed" in name or "OUR" in name:
            short_lbl = "OUR Method (Gated-MLP)"
        elif "Isolated" in name:
            short_lbl = f"{name.replace('Isolated ', '').upper()} (min-row)"
        else:
            short_lbl = f"{name.replace('Averaged ', '').upper()} (all-patch)"
        visual_labels.append(short_lbl)
        visual_plccs.append(val)

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(14.2, 5.8), dpi=300)

    # 💡 【莫兰迪色彩对齐矩阵】：每种指标家族的“min框”和“all-patch平均”绑定同一种质感颜色，实现完美的方法对应
    morandi_colors = [
        '#d62728',  # 1. OUR方法独占耀眼学术红
        '#4e79a7', '#4e79a7',  # 2. BRISQUE 家族 (深海蓝)
        '#f28e2b', '#f28e2b',  # 3. NIQE 家族 (莫兰迪橙)
        '#e15759', '#e15759',  # 4. NRQM 家族 (淡红)
        '#76b7b2', '#76b7b2',  # 5. PI 家族 (青瓷绿)
        '#59a14f', '#59a14f',  # 6. CLIP-IQA 家族 (森林绿)
        '#edc948', '#edc948',  # 7. MANIQA 家族 (芥末黄)
        '#b07aa1', '#b07aa1',  # 8. NIMA 家族 (浅紫)
        '#ff9da7', '#ff9da7',  # 9. PAQ2PIQ 家族 (珊瑚粉)
        '#9c755f', '#9c755f',  # 10. CNNIQA 家族 (浅棕)
        '#bab0ac', '#bab0ac',  # 11. DBCNN 家族 (高级灰)
        '#9370db', '#9370db'  # 12. MUSIQ 家族 (经典紫)
    ]

    bars = ax.bar(visual_labels, visual_plccs, color=morandi_colors, edgecolor='#5a5a5a', linewidth=0.7, width=0.55)
    ax.set_ylabel('Test PLCC Metric Score', fontsize=11, fontweight='bold', labelpad=10)
    ax.set_title('Quantitative Unified Benchmark: 11 Baseline Methods vs. Our Proposed Framework', fontsize=12,
                 fontweight='bold', pad=15)
    ax.set_ylim(0, 1.22)
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    for bar in bars:
        yval = bar.get_height()
        # 字体微调为 7 号，采取 45 度偏转斜挂，数字之间保留完美的网格呼吸间隙
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.015, f"{yval:.4f}",
                ha='center', va='bottom', fontsize=7, fontweight='bold', rotation=45, color='#2c3e50')

    plt.xticks(rotation=40, ha='right', fontsize=7.5, fontweight='bold')
    plt.yticks(fontsize=9)

    # 底部预留 35% 给倾斜名字，右侧预留 32% 作为专属双列图例安全舱，100%防止边缘字符截断
    fig.subplots_adjust(right=0.68, bottom=0.35)

    leg = ax.legend(bars, visual_labels, fontsize=7, loc='center left', bbox_to_anchor=(1.03, 0.5),
                    frameon=True, edgecolor='#e2e8f0', framealpha=0.95, labelspacing=0.5)
    leg.set_draggable(True)

    plt.savefig(BAR_PLOT_SAVE_PATH, bbox_inches='tight')
    print(f"🎉 [图表资产收割成功] 全量 23 柱对比学术柱状图已保存: {BAR_PLOT_SAVE_PATH}")
    print("🖥️ 正在拉起交互式图形窗口，您可以用鼠标按住图例框拖动微调，调整满意后手动关闭窗口即可。")
    plt.show()


if __name__ == '__main__':
    main()
