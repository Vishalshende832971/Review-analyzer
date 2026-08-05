# ──────────────────────────────────────────────────────────────────────────────
# pdf_export.py — Manager-facing PDF report generation
# ──────────────────────────────────────────────────────────────────────────────

import io
import datetime

import plotly.graph_objects as go
from fpdf import FPDF

from src.config import PDF_TITLE, PDF_FONT_FAMILY, PDF_MARGIN


class ReportPDF(FPDF):
    """Custom FPDF subclass with header/footer styling."""

    def __init__(self, domain: str = "General", **kwargs):
        super().__init__(**kwargs)
        self.domain = domain
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        self.set_font(PDF_FONT_FAMILY, "B", 10)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, PDF_TITLE, align="L")
        self.cell(0, 8, self.domain, align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(200, 200, 200)
        self.line(PDF_MARGIN, self.get_y(), self.w - PDF_MARGIN, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font(PDF_FONT_FAMILY, "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(
            0, 10,
            f"Generated on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
            f"Page {self.page_no()}/{{nb}}",
            align="C",
        )

    def section_title(self, title: str):
        """Add a styled section heading."""
        self.ln(4)
        self.set_font(PDF_FONT_FAMILY, "B", 14)
        self.set_text_color(30, 30, 30)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(59, 130, 246)  # blue accent
        self.set_line_width(0.8)
        self.line(PDF_MARGIN, self.get_y(), PDF_MARGIN + 40, self.get_y())
        self.set_line_width(0.2)
        self.ln(4)

    def body_text(self, text: str):
        """Add body paragraph text."""
        self.set_font(PDF_FONT_FAMILY, "", 10)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def add_chart_image(self, fig: go.Figure, width: int = 180):
        """Convert a Plotly figure to PNG and embed it."""
        try:
            img_bytes = fig.to_image(format="png", width=900, height=450, engine="kaleido")
            img_stream = io.BytesIO(img_bytes)
            self.image(img_stream, w=width)
            self.ln(4)
        except Exception as e:
            self.body_text(f"[Chart could not be rendered: {str(e)}]")

    def kpi_row(self, items: list):
        """
        Add a row of KPI boxes.
        items: list of (label, value) tuples.
        """
        col_width = (self.w - 2 * PDF_MARGIN) / len(items)
        y_start = self.get_y()
        for label, value in items:
            x = self.get_x()
            # Box
            self.set_fill_color(245, 247, 250)
            self.rect(x, y_start, col_width - 3, 22, style="F")
            # Value
            self.set_xy(x + 2, y_start + 2)
            self.set_font(PDF_FONT_FAMILY, "B", 16)
            self.set_text_color(30, 30, 30)
            self.cell(col_width - 7, 10, str(value), align="C")
            # Label
            self.set_xy(x + 2, y_start + 12)
            self.set_font(PDF_FONT_FAMILY, "", 8)
            self.set_text_color(100, 100, 100)
            self.cell(col_width - 7, 8, label, align="C")
            self.set_xy(x + col_width, y_start)
        self.set_y(y_start + 26)


def create_report(
    stats: dict,
    charts: dict,
    ai_summary: str,
    recommendations: str,
    domain: str,
    keywords: dict = None,
) -> bytes:
    """
    Generate a multi-page PDF report.

    Parameters
    ----------
    stats : dict from trends.get_summary_stats()
    charts : dict with keys like 'sentiment_dist', 'monthly_trend',
             'category_breakdown', 'keywords' — values are Plotly figures.
    ai_summary : str — AI-generated summary text
    recommendations : str — AI-generated recommendations
    domain : str — selected domain
    keywords : dict — top keywords per sentiment (optional)

    Returns
    -------
    bytes : the PDF file content
    """
    pdf = ReportPDF(domain=domain)
    pdf.alias_nb_pages()

    # ── Page 1: Title + Overview ────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font(PDF_FONT_FAMILY, "B", 22)
    pdf.set_text_color(20, 20, 20)
    pdf.ln(10)
    pdf.cell(0, 12, PDF_TITLE, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(PDF_FONT_FAMILY, "", 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Domain: {domain}", align="C", new_x="LMARGIN", new_y="NEXT")
    if "date_range" in stats:
        pdf.cell(
            0, 8,
            f"Period: {stats['date_range']}",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
    pdf.ln(8)

    # KPI boxes
    kpis = [("Total Reviews", stats.get("total_reviews", "—"))]
    if "positive_pct" in stats:
        kpis.append(("Positive", f"{stats['positive_pct']:.1f}%"))
    if "negative_pct" in stats:
        kpis.append(("Negative", f"{stats['negative_pct']:.1f}%"))
    if "avg_rating" in stats:
        kpis.append(("Avg Rating", f"{stats['avg_rating']}/5"))
    pdf.kpi_row(kpis)
    pdf.ln(4)

    # Sentiment distribution chart
    if "sentiment_dist" in charts and charts["sentiment_dist"] is not None:
        pdf.section_title("Sentiment Distribution")
        pdf.add_chart_image(charts["sentiment_dist"])

    # ── Page 2: Category Breakdown ──────────────────────────────────────────
    if "category_breakdown" in charts and charts["category_breakdown"] is not None:
        pdf.add_page()
        pdf.section_title("Category Breakdown")
        pdf.add_chart_image(charts["category_breakdown"])

    # ── Page 3: Monthly Trends ──────────────────────────────────────────────
    if "monthly_trend" in charts and charts["monthly_trend"] is not None:
        pdf.add_page()
        pdf.section_title("Monthly Sentiment Trends")
        pdf.add_chart_image(charts["monthly_trend"])

    # ── Page 4: Keywords ────────────────────────────────────────────────────
    if "keywords_chart" in charts and charts["keywords_chart"] is not None:
        pdf.add_page()
        pdf.section_title("Top Keywords by Sentiment")
        pdf.add_chart_image(charts["keywords_chart"])

    # ── Page 5: AI Insights + Recommendations ───────────────────────────────
    pdf.add_page()

    pdf.section_title("AI-Generated Insights")
    pdf.set_font(PDF_FONT_FAMILY, "I", 8)
    pdf.set_text_color(150, 80, 80)
    pdf.cell(
        0, 5,
        "Note: This content was generated by AI based on pre-computed statistics.",
        new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(2)
    if ai_summary:
        pdf.body_text(ai_summary)

    pdf.ln(4)
    pdf.section_title("Recommendations")
    if recommendations:
        pdf.body_text(recommendations)

    # ── Keywords appendix ───────────────────────────────────────────────────
    if keywords:
        pdf.ln(4)
        pdf.section_title("Top Keywords Detail")
        for sentiment, kw_list in keywords.items():
            if kw_list:
                pdf.set_font(PDF_FONT_FAMILY, "B", 10)
                pdf.set_text_color(50, 50, 50)
                pdf.cell(0, 6, f"{sentiment.capitalize()} Reviews:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(PDF_FONT_FAMILY, "", 9)
                kw_str = ", ".join([f"{kw[0]} ({kw[1]:.4f})" for kw in kw_list[:10]])
                pdf.multi_cell(0, 5, kw_str)
                pdf.ln(2)

    return pdf.output()
