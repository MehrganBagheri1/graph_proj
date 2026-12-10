import os
import platform
import sys
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

REVISION_EXCEL = "Revision_Results_Summary.xlsx"
REVISION_CSV_DIR = "revision_results"


def log_environment_info():
    """
    Collect hardware and software versions for Section 4.2 (Reproducibility - Item 12).
    """
    info = [
        {
            "Component": "OS",
            "Details": f"{platform.system()} {platform.release()} ({platform.machine()})",
        },
        {"Component": "Python", "Details": sys.version.split()[0]},
        {"Component": "Processor", "Details": platform.processor() or "Unknown"},
        {"Component": "CPU Cores", "Details": str(os.cpu_count())},
    ]
    for pkg_name in [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "networkx",
        "torch",
        "torch_geometric",
        "shap",
    ]:
        try:
            mod = __import__(pkg_name)
            ver = getattr(mod, "__version__", "installed")
            info.append({"Component": pkg_name, "Details": str(ver)})
        except ImportError:
            info.append({"Component": pkg_name, "Details": "not installed"})

    try:
        import torch

        if torch.cuda.is_available():
            info.append({"Component": "CUDA", "Details": str(torch.version.cuda)})
            info.append({"Component": "GPU", "Details": torch.cuda.get_device_name(0)})
        else:
            info.append({"Component": "GPU", "Details": "CPU only"})
    except Exception:
        pass

    df_env = pd.DataFrame(info)
    save_sheet(df_env, "Environment_Info")
    return df_env


def _style_worksheet(ws):
    header_fill = PatternFill(
        start_color="1F4E78", end_color="1F4E78", fill_type="solid"
    )
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    zebra_fill = PatternFill(
        start_color="F2F6FA", end_color="F2F6FA", fill_type="solid"
    )
    white_fill = PatternFill(
        start_color="FFFFFF", end_color="FFFFFF", fill_type="solid"
    )
    data_font = Font(name="Calibri", size=11, color="000000")
    thin_side = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws.row_dimensions[1].height = 26
    for col_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        cell.border = border

    for row_idx in range(2, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 20
        row_fill = zebra_fill if row_idx % 2 == 0 else white_fill
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.font = data_font
            cell.border = border
            if col_idx <= 2:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(
            len(str(ws.cell(row=r, column=col_idx).value or ""))
            for r in range(1, ws.max_row + 1)
        )
        ws.column_dimensions[col_letter].width = min(max_len + 5, 45)

    ws.freeze_panes = "A2"


def save_sheet(df, sheet_name, filepath=REVISION_EXCEL):
    """
    Save a DataFrame to a named sheet in Revision_Results_Summary.xlsx (preserving other sheets)
    and also write a CSV backup in revision_results/.
    """
    os.makedirs(REVISION_CSV_DIR, exist_ok=True)
    safe_sheet = sheet_name[:31]
    csv_path = os.path.join(REVISION_CSV_DIR, f"{safe_sheet}.csv")
    df.to_csv(csv_path, index=False)

    existing_sheets = {}
    if os.path.exists(filepath):
        try:
            xls = pd.ExcelFile(filepath)
            for s in xls.sheet_names:
                existing_sheets[s] = pd.read_excel(filepath, sheet_name=s)
        except Exception:
            existing_sheets = {}

    existing_sheets[safe_sheet] = df

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        for s_name, s_df in existing_sheets.items():
            s_df.to_excel(writer, sheet_name=s_name, index=False)
            _style_worksheet(writer.sheets[s_name])

    print(f"[SAVED] Sheet '{safe_sheet}' ({len(df)} rows) -> {filepath} & {csv_path}")
