import os
import glob
import numpy as np
import pandas as pd
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

# ----------------- 🛠️ 实验环境与物理路径精准对齐 -----------------
IMAGE_ROOT_DIR = r"D:\测试图像\火车标注数据集--cqu自建\data\images"
BASE_OUTPUT_DIR = "./spatial_visualization_results"
CACHE_DIR = os.path.join(BASE_OUTPUT_DIR, "spatial_cache")
CACHE_NPZ_PATH = os.path.join(CACHE_DIR, "live_spatial_bins_data.npz")

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_BENCHMARK_DIR := "./spatial_visualization_results", f"spatial_run_{TIMESTAMP}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SPATIAL_MATRIX_SAVE_PATH = os.path.join(OUTPUT_DIR, "target_sampling_spatial_3x3_matrix.png")
SPATIAL_CSV_SAVE_PATH = os.path.join(OUTPUT_DIR, "spatial_sampled_images_summary.csv")


def calculate_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    return interArea / float(
        (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]) + (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]) - interArea + 1e-8)


def draw_academic_bounding_boxes(img_pill, df_csv, bfinal_box, max_w, max_h):
    tw, th = 600, 380
    img_res = img_pill.resize((tw, th), Image.Resampling.BICUBIC)
    sx, sy = tw / max_w, th / max_h
    draw = ImageDraw.Draw(img_res)

    df_samples = df_csv[df_csv['id'].astype(str).str.isnumeric()].copy()
    df_samples['id_int'] = df_samples['id'].astype(int)
    df_p = df_samples[(df_samples['id_int'] >= 2) & (df_samples['id_int'] <= 101)].copy()

    if not df_p.empty:
        p_list = []
        for _, row in df_p.iterrows():
            p_box = [float(row['x1']), float(row['y1']), float(row['x2']), float(row['y2'])]
            p_list.append((calculate_iou(p_box, bfinal_box), p_box))
        p_list.sort(key=lambda x: x[0], reverse=True)

        # 提取高、中、低3层空间采样框进行绘制
        for idx_p, color in [(0, "#00ff00"), (len(p_list) // 2, "#ffaa00"), (-1, "#00aaff")]:
            if len(p_list) > idx_p:
                b = p_list[idx_p][1]
                draw.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=color, width = 7)

    draw.rectangle([bfinal_box[0] * sx, bfinal_box[1] * sy, bfinal_box[2] * sx, bfinal_box[3] * sy], outline="#d62728",
                   width = 10)
    return img_res


def main():
    if not os.path.exists(CACHE_NPZ_PATH):
        print("⚠️ 错误：未检测到空间数据缓存，请优先运行前向扫描引擎：runner_spatial_scan.py")
        return

    print(f"🎨 [九宫格矢量拼接引擎启动] 正在提取路径指纹并拼合 3x3 Matrix... [run_{TIMESTAMP}]")
    data = np.load(CACHE_NPZ_PATH)
    paths, metrics = data['paths'], data['metrics']

    panels_list, table_rows = [], []
    tags = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
    r_lbls = ["Top-Horizon", "Mid-Horizon", "Bottom-Horizon"]
    c_lbls = ["Left-Zone", "Center-Zone", "Right-Zone"]

    for idx in range(9):
        r, c = idx // 3, idx % 3
        csv_p = str(paths[idx])
        m = metrics[idx]
        max_w, max_h, bfinal_box = m[0], m[1], [m[2], m[3], m[4], m[5]]
        cx, cy = m[6], m[7]

        real_img_name = os.path.basename(csv_p).split("_IQA_Experiment")[0]
        img_pill = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
            t_path = os.path.join(IMAGE_ROOT_DIR, f"{real_img_name}{ext}")
            if os.path.exists(t_path):
                img_pill = Image.open(t_path).convert("RGB")
                break
        if img_pill is None: img_pill = Image.new("RGB", (600, 380), color="#e2e8f0")

        img_with_boxes = draw_academic_bounding_boxes(img_pill, pd.read_csv(csv_p), bfinal_box, max_w, max_h)

        strip_h = 45
        img_cooked = Image.new("RGB", (600, 380 + strip_h), color="white")
        img_cooked.paste(img_with_boxes, (0, 0))

        draw_s = ImageDraw.Draw(img_cooked)
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except IOError:
            font = ImageFont.load_default()

        lbl = f"({tags[idx]}) {r_lbls[r]}_{c_lbls[c]}  |  Target Center: [{cx:.2f}, {cy:.2f}]"
        t_box = draw_s.textbbox((0, 0), lbl, font=font)
        draw_s.text(((600 - (t_box[2] - t_box[0])) // 2, 380 + (strip_h - (t_box[3] - t_box[1])) // 2 - 2), lbl,
                    fill="black", font=font)

        table_rows.append({"Panel Tag": f"({tags[idx]})", "Spatial Allocation": f"{r_lbls[r]}_{c_lbls[c]}",
                           "Target Image Original Name": real_img_name, "Target Center X(%)": f"{cx * 100:.1f}%",
                           "Target Center Y(%)": f"{cy * 100:.1f}%"})
        panels_list.append(img_cooked)
        print(
            f" 🎬 [Panel ({tags[idx]})] ──> 已完成线描渲染: {real_img_name:<20} | 中心点: [{cx * 100:.1f}%, {cy * 100:.1f}%]")

    # 3x3 空间物理粘合
    sub_w, sub_h = panels_list[0].size
    matrix_canvas = Image.new("RGB", (sub_w * 3 + 24, sub_h * 3 + 24), color="white")
    for row in range(3):
        for col in range(3):
            matrix_canvas.paste(panels_list[row * 3 + col], (col * (sub_w + 12), row * (sub_h + 12)))

    matrix_canvas.save(SPATIAL_MATRIX_SAVE_PATH, "PNG", dpi=(300, 300))
    pd.DataFrame(table_rows).to_csv(SPATIAL_CSV_SAVE_PATH, index=False, encoding='utf-8')
    print(
        "=" * 96 + f"\n🎉 成果一：空间采样明细 CSV 表格已固化: {SPATIAL_CSV_SAVE_PATH}\n🎉 成果二：300 DPI 顶刊级 3x3 空间分布复合大图已固化: {SPATIAL_MATRIX_SAVE_PATH}\n" + "=" * 96)


if __name__ == '__main__':
    main()
