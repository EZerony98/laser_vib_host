import json
from openpyxl import Workbook

from .csv_exporter import REPORT_FIELDS, TRIAL_METRICS, report_values


def export_history(path, rows):
    book = Workbook()
    summary = book.active
    summary.title = "测试流水"
    summary.append(["时间", "数据来源", "产品SN", "结果输出", "采集次数", "判定详情",
                    *REPORT_FIELDS.values(), *TRIAL_METRICS])
    details = book.create_sheet("V3.4量化指标")
    keys = ("FM", "FH", "FU", "R1", "R2", "R3", "R4", "R5", "R6", "Sev_34",
            "F1X", "A300", "A600", "W5_sn", "SN14790", "U30G")
    details.append(["时间", "数据来源", *keys])
    for row in rows:
        metrics = json.loads(row["metrics"])
        summary.append([*(row[key] for key in ("time", "source", "serial", "output", "attempts", "detail")),
                        *report_values(row, metrics)])
        details.append([row["time"], row["source"], *(metrics.get(k) for k in keys)])
    for sheet in book:
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.column_dimensions["A"].width = 23
        sheet.column_dimensions["B"].width = 48
    book.save(path)
