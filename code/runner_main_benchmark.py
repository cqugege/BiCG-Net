import os
import glob
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import pearsonr, spearmanr

# 导入底层组件
from dataset_factory import get_train_test_loaders
from model import ContextAwareHeteroMLP

# ----------------- 🛠️ 实验环境与物理路径精准对齐 -----------------
DATA_DIR = r"D:\2026_04_13_output_iqa\20260413211822"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_BENCHMARK_DIR = "./main_benchmark_results"
os.makedirs(BASE_BENCHMARK_DIR, exist_ok=True)

# 💡 定义主性能计算的独立缓存目录
CACHE_DIR = os.path.join(BASE_BENCHMARK_DIR, "benchmark_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# 固化中间计算活数据的物理路径
METRICS_CSV_PATH = os.path.join(CACHE_DIR, "live_benchmark_metrics.csv")
PREDS_GTS_NPZ_PATH = os.path.join(CACHE_DIR, "live_preds_gts_array.npz")


def glob_best_model_path():
    """全自动精确检索第一阶段主程序跑出的最新时间戳下的最佳pth权重文件"""
    paths = sorted(glob.glob("./experiment_results/run_*/best_gated_model.pth"))
    return paths[-1] if len(paths) > 0 else "none"


def extract_image_real_name(file_path):
    """精准解包：切开后缀并强行将其还原为纯字符串格式，彻底粉碎 unhashable 报错"""
    base_name = os.path.basename(file_path)
    for suffix in ["_IQA_Experiment.csv", "_IQA_Experiment.xlsx"]:
        if suffix in base_name:
            return str(base_name.split(suffix)[0])
    return str(base_name)


def main():
    print("🎬 启动 [第一篇论文：主性能实时全量重计算] 数值引擎...")
    train_loader, test_loader = get_train_test_loaders(DATA_DIR, batch_size=512)
    if train_loader is None or test_loader is None:
        return

    raw_yb, raw_yc = train_loader.dataset.Y_b, train_loader.dataset.Y_c
    yb_min, yb_max = raw_yb.min(), raw_yb.max()
    yc_min, yc_max = raw_yc.min(), raw_yc.max()

    best_path = glob_best_model_path()
    model = ContextAwareHeteroMLP().to(DEVICE)
    if os.path.exists(best_path):
        print(f"📂 挂载历史最优Checkpoint，启动实时推理特征抽取: {best_path}")
        model.load_state_dict(torch.load(best_path, map_location=DEVICE)['model_state_dict'])
    model.eval()

    # 完美还原测试集原始顺序
    file_pattern = os.path.join(DATA_DIR, "*.csv")
    all_files = sorted(glob.glob(file_pattern))
    import random
    random.seed(42)
    random.shuffle(all_files)
    split_idx = int(len(all_files) * 0.8)
    test_files_route = all_files[split_idx:]

    single_metrics = ['brisque', 'niqe', 'nrqm', 'pi', 'clipiqa+', 'maniqa', 'nima', 'paq2piq', 'cnniqa', 'dbcnn',
                      'musiq']
    negative_metrics = ['brisque', 'niqe']

    image_preds_dict = {}
    image_gts_dict = {}
    single_methods_data = {m: {"min_box": [], "patch_avg": []} for m in single_metrics}

    start_idx = 0
    print("⏳ [Live 计算] 正在执行本文模型前向推理，现场实时融合成像总分与高斯标签...")
    with torch.no_grad():
        for batch_x, batch_yb, batch_yc in test_loader:
            batch_x = batch_x.to(DEVICE)
            pred_b, _, pred_c, _ = model(batch_x)

            norm_test_yb = 1.0 - ((batch_yb - yb_min) / (yb_max - yb_min + 1e-8))
            norm_test_yc = (batch_yc - yc_min) / (yc_max - yc_min + 1e-8)

            preds = (0.5 * pred_b + 0.5 * pred_c).cpu().numpy().flatten()
            gts = (0.5 * norm_test_yb + 0.5 * norm_test_yc).numpy().flatten()

            for i in range(len(preds)):
                file_idx = (start_idx + i) // 100
                file_idx = min(file_idx, len(test_files_route) - 1)
                real_csv_path = test_files_route[file_idx]

                real_img_name = extract_image_real_name(real_csv_path)

                if real_img_name not in image_preds_dict:
                    image_preds_dict[real_img_name] = []
                    image_gts_dict[real_img_name] = []
                image_preds_dict[real_img_name].append(preds[i])
                image_gts_dict[real_img_name].append(gts[i])
            start_idx += len(batch_x)

    print("⏳ [Live 计算] 正在提取 11 种对比指标的双观察尺度物理分值...")
    our_model_preds_array, final_img_gts_array = [], []
    unique_names = list(image_preds_dict.keys())

    # 建立一个高速检索集合，用于文件级精准去重过滤
    unique_names_set = set(unique_names)

    for name in unique_names:
        our_model_preds_array.append(np.mean(image_preds_dict[name]))
        final_img_gts_array.append(np.mean(image_gts_dict[name]))

    our_model_preds_array = np.array(our_model_preds_array)
    final_img_gts_array = np.array(final_img_gts_array)

    # 🔥 【终极长度修复防线】：严格依据 unique_names_set 过滤提取对比指标，锁死两端数组长度完全对称！
    for real_csv_path in test_files_route:
        current_img_name = extract_image_real_name(real_csv_path)
        # 🛡️ 如果当前文件没有被模型实际读入（属于脏数据被跳过），直接剔除不参与指标统计！
        if current_img_name not in unique_names_set:
            continue

        df = pd.read_csv(real_csv_path)
        df['id'] = df['id'].astype(str).str.strip()
        min_row = df[df['id'].isin(['min', 'MIN'])]
        df_samples = df[~df['id'].isin(['min', 'max', 'reg', 'MIN', 'MAX', 'REG'])]

        for m in single_metrics:
            val_min = float(min_row[m].iloc[0]) if not min_row.empty and m in min_row.columns else (
                float(df_samples[m].mean()) if not df_samples.empty else 0.0)
            val_avg = float(df_samples[m].mean()) if not df_samples.empty else 0.0
            if m in negative_metrics:
                val_min, val_avg = -val_min, -val_avg
            single_methods_data[m]["min_box"].append(val_min)
            single_methods_data[m]["patch_avg"].append(val_avg)

    # 现场测算相关系数，彻底告别硬编码
    table_rows = []
    our_live_plcc, _ = pearsonr(our_model_preds_array, final_img_gts_array)
    our_live_srcc, _ = spearmanr(our_model_preds_array, final_img_gts_array)

    table_rows.append({"Quality Framework Evaluation Scheme": "OUR Joint Context-Gated Multi-Task MLP (Proposed)",
                       "Evaluation Scale": "Image-level Aggregate", "Test PLCC": f"{our_live_plcc:.4f}",
                       "Test SRCC": f"{our_live_srcc:.4f}"})

    for m in single_metrics:
        vec_min = np.nan_to_num(np.array(single_methods_data[m]["min_box"]))
        plcc_min, _ = pearsonr(vec_min, final_img_gts_array)
        srcc_min, _ = spearmanr(vec_min, final_img_gts_array)
        table_rows.append({"Quality Framework Evaluation Scheme": f"Isolated {m.upper()}",
                           "Evaluation Scale": "Target Min-Box (min-row)", "Test PLCC": f"{abs(plcc_min):.4f}",
                           "Test SRCC": f"{abs(srcc_min):.4f}"})

        vec_avg = np.nan_to_num(np.array(single_methods_data[m]["patch_avg"]))
        plcc_avg, _ = pearsonr(vec_avg, final_img_gts_array)
        srcc_avg, _ = spearmanr(vec_avg, final_img_gts_array)
        table_rows.append({"Quality Framework Evaluation Scheme": f"Averaged {m.upper()}",
                           "Evaluation Scale": "Full-Sample Average (All Patches)", "Test PLCC": f"{abs(plcc_avg):.4f}",
                           "Test SRCC": f"{abs(srcc_avg):.4f}"})

    # 将活数据持久化写入高速缓存区
    pd.DataFrame(table_rows).to_csv(METRICS_CSV_PATH, index=False, encoding='utf-8')
    np.savez(PREDS_GTS_NPZ_PATH, unique_names=unique_names, our_model_preds_array=our_model_preds_array,
             final_img_gts_array=final_img_gts_array, our_live_plcc=our_live_plcc)

    print("\n" + "=" * 23 + " 📝 现场实时重计算 ── 论文标准主性能 Benchmark 总表 " + "=" * 23)
    print(pd.DataFrame(table_rows).to_string(index=False))
    print("=" * 96)
    print("✅ 数据计算流执行结束！全部活数据已存入缓存。请立刻执行下一个绘图脚本收割插图。")


if __name__ == '__main__':
    main()
