import os
from datetime import datetime
from fpdf import FPDF

COLORS = {
    "Benign": (245, 158, 11),
    "Malignant": (220, 38, 38),
    "Normal": (34, 197, 94),
}
BADGE_COLORS = {
    "HIGH": (22, 163, 74),
    "MODERATE": (217, 119, 6),
    "LOW": (220, 38, 38),
}
BADGE_MESSAGES = {
    "HIGH": "Strong model agreement. Still requires clinician confirmation.",
    "MODERATE": "Review carefully with CT history and specialist opinion.",
    "LOW": "Uncertain result. Do not use without radiologist review.",
}


def _conf_level(conf_pct: float) -> str:
    if conf_pct >= 85:
        return "HIGH"
    if conf_pct >= 60:
        return "MODERATE"
    return "LOW"


def _safe_text(value: str) -> str:
    return str(value).replace("–", "-").replace("—", "-").replace("·", "-")


def generate_report_pdf(data: dict, orig_path: str | None, image_paths: dict[str, str] | None) -> bytes:
    cls = data["predicted_class"]
    conf_pct = data["confidence"] * 100
    probs = data["probabilities"]
    is_abnormal = data.get("is_abnormal", cls != "Normal")
    ts = datetime.now().strftime("%B %d, %Y  %H:%M")
    level = _conf_level(conf_pct)

    cr, cg, cb = COLORS.get(cls, (99, 102, 241))
    br, bg, bb = BADGE_COLORS[level]

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    m = pdf.l_margin
    w = pdf.w - 2 * m

    pdf.set_fill_color(7, 17, 31)
    pdf.rect(0, 0, 210, 32, style="F")
    pdf.set_y(8)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "Lung Cancer Detection Report", align="C", ln=True)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(165, 180, 252)
    pdf.cell(0, 6, f"Generated {ts} - EfficientNet-B0 + Grad-CAM XAI", align="C", ln=True)
    pdf.set_y(40)

    pdf.set_fill_color(cr, cg, cb)
    pdf.rect(m, pdf.get_y(), 3, 25, style="F")
    pdf.set_x(m + 7)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(cr, cg, cb)
    pdf.cell(0, 12, cls, ln=True)

    pdf.set_x(m + 7)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(55, 7, f"Confidence: {conf_pct:.1f}%")
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(br, bg, bb)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(42, 6, f"  {level} CONFIDENCE  ", fill=True, ln=True)

    pdf.set_x(m + 7)
    flag = "ABNORMAL / LESION CLASS" if is_abnormal else "NORMAL CLASS"
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(220, 38, 38) if is_abnormal else pdf.set_text_color(22, 163, 74)
    pdf.cell(0, 6, flag, ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(w, 4.5, _safe_text(BADGE_MESSAGES[level]))
    pdf.ln(5)

    def section(title: str):
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(0, 5, title, ln=True)
        pdf.set_draw_color(226, 232, 240)
        pdf.line(m, pdf.get_y(), m + w, pdf.get_y())
        pdf.ln(4)

    section("PROBABILITY BREAKDOWN")
    bar_max = w - 58
    for name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        pct = prob * 100
        c = COLORS.get(name, (99, 102, 241))
        bold = "B" if name == cls else ""
        pdf.set_font("Helvetica", bold, 9)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(44, 6, name)
        pdf.set_fill_color(241, 245, 249)
        pdf.rect(pdf.get_x(), pdf.get_y() + 1.5, bar_max, 3.5, style="F")
        pdf.set_fill_color(*c)
        pdf.rect(pdf.get_x(), pdf.get_y() + 1.5, bar_max * prob, 3.5, style="F")
        pdf.set_x(m + 44 + bar_max + 3)
        pdf.set_text_color(*c) if name == cls else pdf.set_text_color(100, 116, 139)
        pdf.cell(14, 6, f"{pct:.1f}%", ln=True)
    pdf.ln(7)

    section("CT IMAGE AND EXPLAINABLE AI VIEWS")
    img_paths = image_paths or {}
    panels = [
        (orig_path, "Original CT"),
        (img_paths.get("overlay"), "Grad-CAM Overlay"),
        (img_paths.get("lung_window"), "Enhanced Lung Window"),
        (img_paths.get("pseudo_histo"), "Pseudo-Histology Color View"),
        (img_paths.get("edge_map"), "Edge / Contour View"),
    ]
    col_w = (w - 6) / 2
    img_h = col_w * 0.78
    x_positions = [m, m + col_w + 6]
    col = 0
    for path, label in panels:
        if not path or not os.path.exists(path):
            continue
        x = x_positions[col]
        y = pdf.get_y()
        pdf.image(path, x=x, y=y, w=col_w, h=img_h)
        pdf.set_xy(x, y + img_h + 1)
        pdf.set_font("Helvetica", "I", 7.5)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(col_w, 4, label, align="C")
        if col == 0:
            col = 1
            pdf.set_y(y)
        else:
            col = 0
            pdf.set_y(y + img_h + 8)
    if col == 1:
        pdf.set_y(pdf.get_y() + img_h + 8)

    section("INTERPRETATION NOTES")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(51, 65, 85)
    notes = (
        "Grad-CAM highlights the regions most influential to the AI decision. The enhanced lung-window, "
        "pseudo-histology color, and edge/contour panels are derived from the same uploaded CT image to help visual review. "
        "They are not a replacement for real histopathology, radiology workflow, biopsy, or physician diagnosis."
    )
    pdf.multi_cell(w, 4.6, _safe_text(notes))
    pdf.ln(5)

    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(226, 232, 240)
    disclaimer = (
        "DISCLAIMER: This report is generated by an AI model for educational and research purposes only. "
        "It is not a substitute for professional medical diagnosis. Always consult a qualified radiologist, oncologist, "
        "or physician before making medical decisions."
    )
    pdf.multi_cell(w, 4.5, _safe_text(disclaimer), border=1, fill=True)

    return bytes(pdf.output())
