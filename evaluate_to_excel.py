import math
import time
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from app.agent import run_agent

INPUT_FILE = Path("Sample qestions.xlsx")
OUTPUT_FILE = Path("reports/Sample_questions.xlsx")

FALLBACK_QUESTIONS = [
    (1, "How do you cope with scanxiety, waiting room distress, and emotional panic while awaiting biopsy, mammogram, or scan results?"),
    (2, "What practical steps, questions for providers, and coping strategies are recommended while waiting for breast diagnostic test and biopsy results?"),
    (3, "For women with single hormone receptor-positive breast cancer (ER+/PR-/HER2-), what endocrine therapy and chemotherapy were recommended?"),
    (4, "When choosing between lumpectomy with radiation versus mastectomy (with or without reconstruction), what key factors determined your decision?"),
    (5, "How do you manage persistent, treatment-induced abdominal weight gain and belly fat after chemotherapy and hormone therapy?"),
    (6, "My mother has been on Arimidex (anastrozole) for over 3 years and recently developed severe knee pain in her right leg. Can aromatase inhibitors cause severe localized joint pain, and what helped relieve it?"),
    (7, "For women over 70 facing intensive cancer therapies, how do you decide when to stop aggressive treatment and prioritize quality of life?"),
    (8, "Can women who had prior breast radiation therapy share successful experiences and complication rates with delayed implant reconstruction?"),
    (9, "What were your experiences with lumpectomy recovery, incision healing, radiation changes, and long-term breast symmetry?"),
    (10, "During my first cycle of Taxotere and Cytoxan (TC), severe hyponatremia triggered seizures and hospitalization. Has anyone had severe electrolyte drops on TC, and how was your regimen adjusted?"),
    (11, "My surgeon recommends a bilateral mastectomy, but I am terrified of anesthesia and losing my breasts. How did others overcome intense fear of mastectomy surgery and body image changes?"),
    (12, "I was diagnosed with metastatic breast cancer with liver metastases and am starting chemotherapy. How do you cope with the overwhelming initial shock and fear of a Stage IV liver mets diagnosis?"),
    (13, "Did targeted radiation therapy effectively relieve pain from breast cancer bone metastases, and did it help stabilize skeletal lesions?"),
    (14, "In my early 50s and newly menopausal, I have developed sudden joint and bone pain. How do you distinguish menopausal or endocrine therapy arthralgia from bone metastases?"),
    (15, "What mindfulness, visualization, meditation, or spiritual practices helped you cope with the emotional and physical trauma of cancer treatment?"),
    (16, "Why is it so difficult to lose weight on tamoxifen or aromatase inhibitors, and what nutrition or exercise plans successfully reduced body fat?"),
    (17, "How long did chemo brain, memory lapses, and mental fog persist after finishing chemotherapy, and did anything help restore cognitive sharpness?"),
    (18, "One month after finishing active breast cancer treatment, I am struggling with severe fatigue and aggravated sciatica. How did you gradually rebuild physical stamina and emotional joy?"),
    (19, "How long after concluding 5 to 10 years of aromatase inhibitor therapy did severe joint stiffness and bone pain begin to improve?"),
    (20, "What sustainable dietary and exercise routines helped you lose weight after chemotherapy-induced early menopause and years of hormone blockers?"),
]


def load_questions() -> list[tuple[int, str]]:
    """Load S.No (Col A) and Question (Col B) directly from Sample qestions.xlsx."""
    if INPUT_FILE.exists():
        wb_in = openpyxl.load_workbook(INPUT_FILE, data_only=True)
        ws_in = wb_in.active
        loaded = []
        for idx, row in enumerate(ws_in.iter_rows(values_only=True), start=1):
            if row and len(row) >= 2 and row[1]:
                q_num = int(row[0]) if isinstance(row[0], (int, float)) else idx
                loaded.append((q_num, str(row[1]).strip()))
        if loaded:
            return loaded
    return FALLBACK_QUESTIONS


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    questions = load_questions()

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"

    # Row 1 Header across Columns A to E
    headers = ["S.No", "Question", "Our System Answer", "ChatGPT Answer", "Comparison"]
    ws.append(headers)

    header_fill = PatternFill(start_color="B8336A", end_color="B8336A", fill_type="solid")
    thin_side = Side(style="thin", color="D9D9D9")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for col_idx in range(1, 6):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border
    ws.row_dimensions[1].height = 28

    for idx, (s_no, query) in enumerate(questions, start=1):
        excel_row = idx + 1
        print(f"[{idx}/{len(questions)}] Running Q{s_no}: {query[:75]}...")
        try:
            result = run_agent(user_query=query, chat_history=[])
            answer = result["answer"].strip()
        except Exception as exc:  # noqa: BLE001
            answer = f"ERROR: {exc}"

        # Col A = S.No, Col B = Question, Col C = Our System Answer, Col D = ChatGPT Answer, Col E = Comparison
        ws.append([s_no, query, answer, "", ""])

        for col_idx in range(1, 6):
            cell = ws.cell(row=excel_row, column=col_idx)
            cell.font = Font(name="Calibri", size=11)
            cell.border = cell_border
            if col_idx == 1:
                cell.alignment = Alignment(horizontal="center", vertical="top")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

        # Auto-calculate generous row height based on Column C text length (width ~75 chars)
        estimated_lines = max(4, math.ceil(len(answer) / 70) + answer.count("\n") + 1)
        ws.row_dimensions[excel_row].height = max(85, estimated_lines * 16)

        time.sleep(2)  # Gentle pause to stay safely within Gemini free-tier RPM limits

    # Generous spacing across Columns A-E so Cols C, D, E have plenty of breathing room
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 55
    ws.column_dimensions["C"].width = 75
    ws.column_dimensions["D"].width = 75
    ws.column_dimensions["E"].width = 65

    wb.save(OUTPUT_FILE)
    print(f"\nDone! Saved evaluation Excel report to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()