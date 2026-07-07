import numpy as np
import pandas as pd


def fill_exam_templates():
    # 定义处理单个班级的内嵌函数
    def process_single_class(csv_name, template_name, output_name):
        print(f"正在处理：从 {csv_name} 装入 {template_name} ...")

        # 1. 读取核对后的 CSV 数据，强制所有列为字符串防止丢失前导 0
        try:
            df_csv = pd.read_csv(csv_name, dtype=str)
        except Exception as e:
            print(f"❌ 读取 {csv_name} 失败: {e}")
            return

        # 2. 读取正考模板文件
        try:
            df_tpl = pd.read_excel(template_name, dtype=str)
        except Exception as e:
            print(f"❌ 读取 {template_name} 失败: {e}")
            return

        # 去除主键列的空格
        for df in [df_csv, df_tpl]:
            for col in ["学号", "姓名", "学号（必填）", "姓名（必填）"]:
                if col in df.columns:
                    df[col] = df[col].str.strip()

        # 3. 创建用于快速查找的字典
        # 键为 (学号, 姓名)，值为该行数据的字典
        csv_dict = df_csv.set_index(["学号", "姓名"]).to_dict(orient="index")

        # 4. 遍历模板表格，根据规则计算并填入数据
        for idx, row in df_tpl.iterrows():
            key = (row["学号（必填）"], row["姓名（必填）"])

            # 初始化默认值
            final_score = ""
            exam_status = "正常考试"

            if key in csv_dict:
                student_data = csv_dict[key]
                check_result = student_data.get("核对结果", "")

                # 分支 A：缺考处理
                if "未找到对应卷面成绩" in check_result:
                    exam_status = "缺考"
                    final_score = ""  # 缺考时卷面总分留空

                # 分支 B：正常考试，进行算法计算
                else:
                    try:
                        # 从 CSV 中转换为浮点数进行数学计算
                        total_score = float(student_data.get("总分", 0))
                        final_exam = float(student_data.get("期末考试", 0))
                        regular_score = float(student_data.get("平时成绩", 0))

                        # 算法规则 1：一致、总分<60、期末>43
                        if (
                            "一致" in check_result
                            and total_score < 60
                            and final_exam > 43
                        ):
                            final_score = "60"

                        # 算法规则 2：总分>60 且 总分*0.7 > 平时成绩
                        elif total_score > 60 and (total_score * 0.7) > regular_score:
                            new_regular = total_score * 0.7
                            # 公式：总分 = 平时成绩 + 期末考试 * 0.7
                            calculated_score = new_regular + (final_exam * 0.7)
                            # 四舍五入保留1位小数（或根据需要调整）
                            final_score = str(round(calculated_score, 1))

                        # 其他情况：直接沿用原总分
                        else:
                            final_score = student_data.get("总分", "")

                    except (ValueError, TypeError):
                        # 如果分数包含非数字（如“缺考”、“作弊”），则直接沿用原文本
                        final_score = student_data.get("总分", "")
            else:
                # 模板里的学生在 CSV 里完全找不到
                exam_status = "缺考"
                final_score = ""

            # 将计算好的值填回模板对应的列中
            df_tpl.at[idx, "理论-组成1(100%)"] = final_score
            df_tpl.at[idx, "考试情况（请使用下拉框选值）"] = exam_status

        # 5. 核心步骤：强制所有单元格转换为文本格式并导出
        df_tpl = df_tpl.astype(str).replace("nan", "")  # 清理空值产生的 'nan'

        # 使用 xlsxwriter 引擎确保 Excel 单元格格式被指定为文本
        try:
            with pd.ExcelWriter(output_name, engine="xlsxwriter") as writer:
                df_tpl.to_excel(writer, index=False, sheet_name="Sheet1")
                workbook = writer.book
                worksheet = writer.sheets["Sheet1"]

                # 设置全表单元格格式为“文本” (@)
                text_format = workbook.add_format({"num_format": "@"})
                # 假设模板总列数不超过 26 列 (A-Z)
                worksheet.set_column("A:Z", None, text_format)

            print(f"📊 成功生成目标文件: {output_name}\n")
        except Exception as e:
            print(f"❌ 写入 Excel 失败: {e}\n")

    # 运行两个班级的数据导入
    process_single_class(
        "II003班总成绩_核对后.csv",
        "正考模板108214-003.xlsx",
        "正考模板108214-003_已装入.xlsx",
    )
    process_single_class(
        "II004班总成绩_核对后.csv",
        "正考模板108214-004.xlsx",
        "正考模板108214-004_已装入.xlsx",
    )


if __name__ == "__main__":
    fill_exam_templates()
