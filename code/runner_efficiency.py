import os
import torch
import time
import pandas as pd
from datetime import datetime
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP

DATA_DIR = r"D:\2026_04_13_output_iqa\20260413211822"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 💡 【核心改进】：创建带有精确运行时间戳的独立输出文件夹
BASE_OUTPUT_DIR = "./efficiency_results"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"efficiency_run_{TIMESTAMP}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 动态绑定 CSV 表格数据的最终保存路径
CSV_SAVE_PATH = os.path.join(OUTPUT_DIR, "efficiency_metrics_summary.csv")

def main():
    print(f"🎬 启动 [实验一：时效性与网络轻量化分析] 独立流水线... [输出子目录: efficiency_run_{TIMESTAMP}]")

    _, test_loader = get_train_test_loaders(DATA_DIR, batch_size=256)
    if test_loader is None:
        return

    model = ContextAwareHeteroMLP().to(DEVICE)
    model.eval()

    # 1. 统计模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. 执行内核硬件预热 (Warm-up)
    dummy_input = torch.randn(1, 17).to(DEVICE)
    for _ in range(100):
        _ = model(dummy_input)

    total_time = 0.0
    total_samples = 0

    print("⏳ 正在密集吞吐测试集，高精度捕捉核心 Latency...")
    with torch.no_grad():
        for batch_x, _, _ in test_loader:
            batch_x = batch_x.to(DEVICE)

            start_time = time.perf_counter()
            _, _, _, _ = model(batch_x)
            end_time = time.perf_counter()

            total_time += (end_time - start_time)
            total_samples += len(batch_x)

    # 3. 计算单张完整大图（聚合100个框）的平均时间
    avg_patch_time_ms = (total_time / total_samples) * 1000
    avg_image_time_ms = avg_patch_time_ms * 100

    # 4. 🔥 【数据落地】：将耗时与轻量化指标自动保存至带有时间戳的独立 CSV 文件中
    efficiency_data = {
        "Metric Parameter Description": [
            "Total Model Parameters",
            "Trainable Model Parameters (M)",
            "Single Patch Evaluation Latency (ms)",
            "Single Full Image Aggregate Latency (ms)"
        ],
        "Quantitative Value": [
            f"{total_params}",
            f"{trainable_params / 1e6:.4f} M",
            f"{avg_patch_time_ms:.4f} ms",
            f"{avg_image_time_ms:.2f} ms"
        ]
    }

    df_eff = pd.DataFrame(efficiency_data)
    df_eff.to_csv(CSV_SAVE_PATH, index=False, encoding='utf-8')

    print("\n" + "=" * 25 + " 📝 论文标准模型效率评测结果 " + "=" * 25)
    print(df_eff.to_string(index=False))
    print("=" * 78)
    print(f"🎉 效率参数评估表格已成功固化保存至 CSV 文件: {CSV_SAVE_PATH}")


if __name__ == '__main__':
    main()
