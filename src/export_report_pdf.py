"""Export reports/FINAL_REPORT.md to reports/Hindi_NER_Final_Assessment_Report.pdf.

Supports Devanagari (Hindi) rendering cleanly via headless HTML -> PDF (WeasyPrint
if installed) or Edge/Chrome `--print-to-pdf` fallback on Windows without extra installs.

Usage:
    python -m src.export_report_pdf
    python -m src.export_report_pdf --input reports/FINAL_REPORT.md --output reports/Hindi_NER_Final_Assessment_Report.pdf
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import shutil
import subprocess
import sys

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm; }}
  body {{
    font-family: "Segoe UI", "Nirmala UI", "Noto Sans Devanagari", Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.45;
    color: #1f2937;
  }}
  h1 {{ font-size: 18pt; border-bottom: 2px solid #2563eb; padding-bottom: 4px; color: #111827; }}
  h2 {{ font-size: 13pt; margin-top: 18px; color: #1e3a8a; border-bottom: 1px solid #d1d5db; padding-bottom: 2px; }}
  h3 {{ font-size: 11pt; margin-top: 12px; color: #1f2937; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 8.8pt; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.5pt; }}
  pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 8px; overflow-x: auto; font-size: 8.5pt; }}
  blockquote {{ border-left: 3px solid #2563eb; margin: 8px 0; padding: 4px 10px; color: #334155; background: #f8fafc; }}
  a {{ color: #2563eb; text-decoration: none; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def markdown_to_html(md_text: str, title: str = "Hindi NER Final Assessment Report") -> str:
    """Convert markdown text to styled HTML using `markdown` package if available."""
    try:
        import markdown  # type: ignore

        body = markdown.markdown(
            md_text,
            extensions=["tables", "fenced_code", "toc"],
        )
    except ImportError:
        body = f"<pre>{html.escape(md_text)}</pre>"
    return HTML_TEMPLATE.format(title=html.escape(title), body=body)


def _find_browser_binary() -> str | None:
    """Locate Chrome/Edge executable for zero-dependency HTML-to-PDF printing."""
    candidates = [
        "msedge",
        "chrome",
        "google-chrome",
        "chromium",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
        if Path(cand).exists():
            return cand
    return None


def export_markdown_to_pdf(input_path: Path, output_path: Path) -> str:
    """Export markdown file to PDF using WeasyPrint or headless Chrome/Edge."""
    if not input_path.exists():
        raise FileNotFoundError(f"Markdown report not found: {input_path}")

    md_text = input_path.read_text(encoding="utf-8")
    html_content = markdown_to_html(md_text, title=input_path.stem)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Option 1: WeasyPrint (best typography when installed)
    try:
        from weasyprint import HTML  # type: ignore

        HTML(string=html_content, base_url=str(input_path.parent)).write_pdf(str(output_path))
        return "weasyprint"
    except Exception:
        pass

    # Option 2: Headless Edge / Chrome (built-in on Windows, great Devanagari font shaping)
    html_path = output_path.with_suffix(".html")
    html_path.write_text(html_content, encoding="utf-8")

    browser = _find_browser_binary()
    if browser is not None:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            f"--print-to-pdf={output_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            return f"browser:{Path(browser).name}"

    raise RuntimeError(
        f"Could not automatically generate PDF, but styled HTML was saved at {html_path}. "
        "Open it in Chrome/Edge and press Ctrl+P -> 'Save as PDF', "
        "or install weasyprint (`pip install markdown weasyprint`)."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export markdown report to PDF.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/FINAL_REPORT.md"),
        help="Input markdown report path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/Hindi_NER_Final_Assessment_Report.pdf"),
        help="Output PDF path.",
    )
    args = parser.parse_args(argv)

    try:
        method = export_markdown_to_pdf(args.input, args.output)
        print(f"Exported PDF ({method}): {args.output}")
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
