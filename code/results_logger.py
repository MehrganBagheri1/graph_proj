import os
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


EXCEL_FILE = "Evaluation_Results_Summary.xlsx"


def _style_worksheet(ws):
	"""
	Apply clean, publication-ready formatting to an openpyxl worksheet.
	"""
	header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
	header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
	zebra_fill = PatternFill(start_color="F2F6FA", end_color="F2F6FA", fill_type="solid")
	white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
	data_font = Font(name="Calibri", size=11, color="000000")

	thin_side = Side(border_style="thin", color="D9D9D9")
	border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

	# Style header row
	ws.row_dimensions[1].height = 26
	for col_idx in range(1, ws.max_column + 1):
		cell = ws.cell(row=1, column=col_idx)
		cell.fill = header_fill
		cell.font = header_font
		cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
		cell.border = border

	# Style data rows
	for row_idx in range(2, ws.max_row + 1):
		ws.row_dimensions[row_idx].height = 22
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

	# Auto-adjust column widths
	for col_idx in range(1, ws.max_column + 1):
		col_letter = get_column_letter(col_idx)
		max_len = max(
			len(str(ws.cell(row=r, column=col_idx).value or ""))
			for r in range(1, ws.max_row + 1)
		)
		ws.column_dimensions[col_letter].width = max_len + 6

	ws.freeze_panes = "A2"


def save_results_to_excel(new_cls_rows=None, new_reg_rows=None, filepath=EXCEL_FILE):
	"""
	Merge new classification and/or regression evaluation rows into a styled Excel workbook.
	Updates existing rows with the same (Model, Task/Target) key without overwriting other models.
	"""
	cls_cols = [
		"Paradigm",
		"Model",
		"Task",
		"Accuracy",
		"Precision",
		"Recall",
		"F-measure",
		"MCC",
		"ROC Area",
	]
	reg_cols = [
		"Paradigm",
		"Model",
		"Target Property",
		"Correlation Coefficient",
		"RMSE",
		"RAE (%)",
	]

	# Load existing sheets if file already exists
	if os.path.exists(filepath):
		try:
			df_cls = pd.read_excel(filepath, sheet_name="Classification_Results")
		except Exception:
			df_cls = pd.DataFrame(columns=cls_cols)

		try:
			df_reg = pd.read_excel(filepath, sheet_name="Regression_Results")
		except Exception:
			df_reg = pd.DataFrame(columns=reg_cols)
	else:
		df_cls = pd.DataFrame(columns=cls_cols)
		df_reg = pd.DataFrame(columns=reg_cols)

	# Update Classification sheet
	if new_cls_rows:
		new_cls_df = pd.DataFrame(new_cls_rows, columns=cls_cols)
		df_cls = pd.concat([df_cls, new_cls_df], ignore_index=True)
		df_cls.drop_duplicates(subset=["Paradigm", "Model", "Task"], keep="last", inplace=True)

	# Update Regression sheet
	if new_reg_rows:
		new_reg_df = pd.DataFrame(new_reg_rows, columns=reg_cols)
		df_reg = pd.concat([df_reg, new_reg_df], ignore_index=True)
		df_reg.drop_duplicates(
			subset=["Paradigm", "Model", "Target Property"], keep="last", inplace=True
		)

	# Write both sheets and apply styling
	with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
		df_cls.to_excel(writer, sheet_name="Classification_Results", index=False)
		df_reg.to_excel(writer, sheet_name="Regression_Results", index=False)

		_style_worksheet(writer.sheets["Classification_Results"])
		_style_worksheet(writer.sheets["Regression_Results"])

	print(f"\n[SAVED] Formatted comparison tables updated in '{filepath}'!")