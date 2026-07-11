"""PDF report generation service."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class ReportService:
    """Generates professional PDF experiment reports."""

    def __init__(self) -> None:
        self.reports_dir = settings.resolve_path(settings.reports_dir)

    def generate(
        self,
        experiment_id: str,
        title: str,
        dataset_summary: dict,
        benchmark: dict,
        profile: dict | None = None,
    ) -> str:
        """Generate a PDF report and return file path."""
        report_id = str(uuid4())
        filename = f"report_{experiment_id}_{report_id}.pdf"
        filepath = self.reports_dir / filename

        doc = SimpleDocTemplate(str(filepath), pagesize=letter)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Heading1"],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.HexColor("#2563EB"),
        )
        story = []

        # Cover
        story.append(Paragraph("Polaris AI Studio", title_style))
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Paragraph(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]))
        story.append(Spacer(1, 0.5 * inch))

        # Dataset Summary
        story.append(Paragraph("Dataset Summary", styles["Heading2"]))
        ds_data = [
            ["Metric", "Value"],
            ["Rows", str(dataset_summary.get("row_count", "N/A"))],
            ["Columns", str(dataset_summary.get("column_count", "N/A"))],
            ["Health Score", str(dataset_summary.get("health_score", "N/A"))],
            ["Task Type", str(dataset_summary.get("task_type", "N/A"))],
        ]
        story.append(self._make_table(ds_data))
        story.append(Spacer(1, 0.3 * inch))

        # Benchmark Leaderboard
        story.append(Paragraph("Benchmark Leaderboard", styles["Heading2"]))
        leaderboard = benchmark.get("leaderboard", [])
        if leaderboard:
            lb_data = [["Rank", "Model", "Primary Metric", "Training Time (s)", "Medal"]]
            for row in leaderboard[:15]:
                lb_data.append([
                    str(row.get("rank", "")),
                    str(row.get("model_name", "")),
                    f"{row.get('primary_metric', 0):.4f}" if row.get("primary_metric") else "N/A",
                    f"{row.get('training_time_sec', 0):.2f}" if row.get("training_time_sec") else "N/A",
                    str(row.get("medal") or ""),
                ])
            story.append(self._make_table(lb_data))
        story.append(Spacer(1, 0.3 * inch))

        # Highlights
        highlights = benchmark.get("highlights", {})
        if highlights:
            story.append(Paragraph("Benchmark Highlights", styles["Heading2"]))
            for key, value in highlights.items():
                story.append(Paragraph(f"<b>{key.replace('_', ' ').title()}:</b> {value}", styles["Normal"]))
            story.append(Spacer(1, 0.3 * inch))

        # Recommendations
        if profile and profile.get("recommendations"):
            story.append(Paragraph("Recommendations", styles["Heading2"]))
            for rec in profile["recommendations"]:
                story.append(Paragraph(f"• {rec}", styles["Normal"]))

        doc.build(story)
        logger.info("Report generated: %s", filepath)
        return str(filepath)

    def _make_table(self, data: list[list[str]]) -> Table:
        table = Table(data, colWidths=[2.5 * inch, 3 * inch])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F4F4F5")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFAFA")]),
        ]))
        return table
