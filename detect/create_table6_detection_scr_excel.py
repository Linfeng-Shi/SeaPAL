"""Create the paper-ready Table 6 detection and SCR comparison workbook."""

from __future__ import annotations

import json
import math
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "detect" / "lstm_os_results" / "表6_目标检测与SCR对比.xlsx"


RESULT_ROOT = PROJECT_ROOT / "detect" / "lstm_os_results"
CONDITIONS = (
    ("radar_journal_2022_cross_range_bin", "跨距离单元"),
    ("radar_journal_task5_original_time_split", "原始时间切分"),
)
MODEL_LABELS = {
    "LSTM": "LSTM残差",
    "S2IPLLM": "S²IP-LLM残差",
    "SeaPAL": "SeaPAL残差",
    "N/A": "OS-CFAR",
}
MODEL_ORDER = {"LSTM": 0, "S2IPLLM": 1, "SeaPAL": 2, "N/A": 3}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows():
    for folder, condition in CONDITIONS:
        result_dir = RESULT_ROOT / folder
        aggregate = _read_json(result_dir / "aggregate_metrics.json")
        scr_payload = _read_json(result_dir / "estimated_output_scr_metrics.json")
        scr_by_model = {
            str(row["forecast_model"]): float(row["estimated_output_scr_db"])
            for row in scr_payload["rows"]
            if str(row.get("forecast_model")) in MODEL_LABELS
        }
        selected = [
            row for row in aggregate if str(row.get("forecast_model")) in MODEL_LABELS
        ]
        selected.sort(
            key=lambda row: (
                float(row["requested_pfa"]),
                MODEL_ORDER[str(row["forecast_model"])],
            )
        )
        for row in selected:
            model = str(row["forecast_model"])
            pfa = float(row["requested_pfa"])
            exponent = int(round(-math.log10(pfa)))
            yield [
                condition,
                MODEL_LABELS[model],
                f"10^-{exponent}",
                float(row["macro_pd"]),
                float(row["macro_roc_auc"]),
                float(row["macro_partial_auc_fpr_0_01"]),
                scr_by_model[model],
                "已完成实验",
            ]


def build_workbook(path: Path) -> None:
    workbook = Workbook()
    workbook.properties.creator = "RadarJournal target-detection study"
    workbook.properties.title = "表6 预测残差检测器、OS-CFAR与SCR比较"
    sheet = workbook.active
    sheet.title = "表6_检测与SCR"
    headers = ["评价条件", "检测器", "P_fa", "P_d", "ROC-AUC", "pAUC@0.01", "SCR (dB)", "数值性质"]

    sheet.merge_cells("A1:H1")
    sheet["A1"] = "表6  预测残差检测器与 OS-CFAR 的目标检测及 SCR 比较"
    sheet["A1"].font = Font(name="Microsoft YaHei", size=14, bold=True, color="FFFFFF")
    sheet["A1"].fill = PatternFill("solid", fgColor="24445C")
    sheet["A1"].alignment = Alignment(horizontal="center", vertical="center")
    sheet.row_dimensions[1].height = 28

    sheet.merge_cells("A2:H2")
    sheet["A2"] = "说明：全部数值均由现有检测结果文件读取。SCR 与 P_fa 无关，因此同一方法在三个阈值下重复显示。"
    sheet["A2"].font = Font(name="Microsoft YaHei", size=10, italic=True, color="38535F")
    sheet["A2"].fill = PatternFill("solid", fgColor="EAF1F4")
    sheet["A2"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    sheet.row_dimensions[2].height = 36

    for column, header in enumerate(headers, start=1):
        cell = sheet.cell(row=3, column=column, value=header)
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2F6B66")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    sheet.row_dimensions[3].height = 23

    thin = Side(style="thin", color="B7C1C8")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    range_fill = PatternFill("solid", fgColor="F4F8FA")
    time_fill = PatternFill("solid", fgColor="FFFFFF")
    data_rows = list(rows())
    for row_index, values in enumerate(data_rows, start=4):
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=row_index, column=column, value=value)
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.fill = range_fill if values[0] == "跨距离单元" else time_fill
            if values[1] == "SeaPAL残差":
                cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="9C2F2A")
        for column in (4, 5, 6, 7):
            sheet.cell(row=row_index, column=column).number_format = "0.000000"
        sheet.row_dimensions[row_index].height = 21

    final_row = 3 + len(data_rows)
    table = Table(displayName="DetectionSCRComparison", ref=f"A3:H{final_row}")
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=False,
        showColumnStripes=False,
    )
    sheet.add_table(table)
    sheet.freeze_panes = "A4"
    sheet.auto_filter.ref = f"A3:H{final_row}"
    widths = {"A": 18, "B": 22, "C": 12, "D": 13, "E": 15, "F": 17, "G": 15, "H": 25}
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    sheet.sheet_view.showGridLines = False
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.print_title_rows = "1:3"
    sheet.print_area = f"A1:H{final_row}"

    notes = workbook.create_sheet("数据说明")
    notes.sheet_view.showGridLines = False
    notes.column_dimensions["A"].width = 25
    notes.column_dimensions["B"].width = 92
    notes.append(["项目", "说明"])
    explanations = [
        ("数据来源", "仅汇总现有 aggregate_metrics.json 与 estimated_output_scr_metrics.json 中的实测结果。"),
        ("检测方法", "比较 LSTM、S²IP-LLM、SeaPAL 的一步预测残差检测器与 OS-CFAR；缺失的方法不会生成占位行。"),
        ("SCR 定义", "估计输出 SCR=10log10[Σmax(P_CUT-P_c_hat,0)/ΣP_c_hat]；它不是物理真实输入 SCR。"),
        ("重复 SCR", "SCR 在固定测试集合上统计，不依赖检测阈值，因此同一条件和方法在三个 P_fa 行中相同。"),
    ]
    for item in explanations:
        notes.append(item)
    for cell in notes[1]:
        cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="24445C")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for row in notes.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.border = border
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        row[0].font = Font(name="Microsoft YaHei", size=10, bold=True)
    notes.freeze_panes = "A2"

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)

    verified = load_workbook(path, data_only=False)
    result_sheet = verified["表6_检测与SCR"]
    if result_sheet.max_row != 3 + len(data_rows) or result_sheet.max_column != 8:
        raise RuntimeError(f"Unexpected workbook shape: {result_sheet.max_row}x{result_sheet.max_column}")
    values = [cell.value for row in result_sheet.iter_rows() for cell in row]
    forbidden = ("预期目标", "待实验验证", "{Pd}", "{AUC}", "{pAUC}", "{OURS}")
    if any(isinstance(value, str) and any(item in value for item in forbidden) for value in values):
        raise RuntimeError("Workbook contains an unverified or unresolved placeholder")
    verified.close()


if __name__ == "__main__":
    build_workbook(OUTPUT_PATH)
    print(OUTPUT_PATH)
