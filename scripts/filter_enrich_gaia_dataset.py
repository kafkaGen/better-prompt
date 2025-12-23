import base64
import json
from pathlib import Path

import pandas as pd
import pdfplumber
from docx import Document
from dotenv import load_dotenv
from openai import OpenAI
from pptx import Presentation


def read_image(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith((".png", ".jpg", ".jpeg")):
        file_path = Path("data/gaia/") / file_path
        with open(file_path, "rb") as f:
            image_data = f.read()
        item["image_base64"] = base64.b64encode(image_data).decode("utf-8")

    return item


def read_audio(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith((".mp3", ".wav", ".m4a", ".webm")):
        file_path = Path("data/gaia/") / file_path
        client = OpenAI()
        with open(file_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1", file=audio_file
            )
        item["context"] = transcription.text

    return item


def read_pdf(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith(".pdf"):
        file_path = Path("data/gaia/") / file_path
        content_parts = []

        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text() or ""
                tables = page.extract_tables()

                page_content = f"=== Page {i} ===\n{page_text}"

                if tables:
                    for j, table in enumerate(tables, 1):
                        # Convert table to markdown format
                        table_str = "\n".join(
                            [
                                " | ".join(str(cell) if cell else "" for cell in row)
                                for row in table
                            ]
                        )
                        page_content += f"\n\n[Table {j}]\n{table_str}"

                content_parts.append(page_content)

        item["context"] = "\n\n".join(content_parts)

    return item


def read_text(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith((".txt", ".py")):
        file_path = Path("data/gaia/") / file_path
        with open(file_path, encoding="utf-8") as f:
            item["context"] = f.read()

    return item


def read_xlsx(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith(".xlsx"):
        file_path = Path("data/gaia/") / file_path
        df_dict = pd.read_excel(file_path, sheet_name=None)
        sheets_text = []

        for sheet_name, df in df_dict.items():
            csv_content = df.to_csv(index=False)
            sheets_text.append(f"=== Sheet: {sheet_name} ===\n{csv_content}")

        item["context"] = "\n\n".join(sheets_text)

    return item


def read_docx(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith(".docx"):
        file_path = Path("data/gaia/") / file_path
        doc = Document(file_path)
        content_parts = []

        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                content_parts.append(para.text)

        # Extract tables
        for i, table in enumerate(doc.tables, 1):
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            content_parts.append(f"\n[Table {i}]\n" + "\n".join(rows))

        item["context"] = "\n".join(content_parts)

    return item


def read_pptx(item: dict) -> dict:
    file_path = item["file_path"]

    if file_path.endswith(".pptx"):
        file_path = Path("data/gaia/") / file_path
        prs = Presentation(file_path)
        slides_text = []

        for i, slide in enumerate(prs.slides, 1):
            slide_content = []

            # Extract text from shapes
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text.strip()
                    if text:
                        slide_content.append(text)

                # Extract tables from slides
                if shape.has_table:
                    table_rows = []
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        table_rows.append(" | ".join(cells))
                    slide_content.append("[Table]\n" + "\n".join(table_rows))

            # Extract speaker notes
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    slide_content.append(f"[Speaker Notes]: {notes}")

            slides_text.append(f"=== Slide {i} ===\n" + "\n".join(slide_content))

        item["context"] = "\n\n".join(slides_text)

    return item


FILE_READ_MAP = {
    ".png": read_image,
    ".jpg": read_image,
    ".jpeg": read_image,
    ".mp3": read_audio,
    ".wav": read_audio,
    ".m4a": read_audio,
    ".webm": read_audio,
    ".pdf": read_pdf,
    ".xlsx": read_xlsx,
    ".docx": read_docx,
    ".pptx": read_pptx,
    ".txt": read_text,
    ".py": read_text,
}


def enrich(item: dict) -> dict:
    if item["file_path"]:
        suffix = Path(item["file_path"]).suffix
        if suffix in FILE_READ_MAP:
            item = FILE_READ_MAP[suffix](item)
    return item


def filter_enrich_gaia_dataset() -> None:
    with open("data/gaia/validation.json", encoding="utf-8") as jf:
        data = json.load(jf)

    data = list(filter(lambda x: x["Level"] in ["1", "2"], data))
    data = list(
        filter(
            lambda x: not x["file_path"]
            or Path(x["file_path"]).suffix in FILE_READ_MAP,
            data,
        )
    )
    data = list(map(enrich, data))

    with open("data/gaia/validation_enriched.json", "w", encoding="utf-8") as jf:
        json.dump(data, jf, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    load_dotenv()
    filter_enrich_gaia_dataset()
