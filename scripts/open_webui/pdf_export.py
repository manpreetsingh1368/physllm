"""
title: PDF Export
description: Create downloadable PDFs from plain text, including blank pages.
version: 1.0.0
"""

from io import BytesIO
import re
from textwrap import TextWrapper


def _pdf(text: str) -> bytes:
    if len(text) > 16_000:
        raise ValueError("PDF text is limited to 16,000 characters.")
    if any(ord(char) < 32 and char not in "\r\n\t" for char in text):
        raise ValueError("PDF text contains an unsupported control character.")
    try:
        text.encode("cp1252")
    except UnicodeEncodeError as error:
        raise ValueError("This PDF exporter supports Western European text.") from error

    wrapper = TextWrapper(width=80, expand_tabs=False, replace_whitespace=False,
                          drop_whitespace=False, break_on_hyphens=False)
    lines = []
    for line in text.splitlines():
        lines.extend(wrapper.wrap(line.expandtabs(4)) or [""])
    if not lines:
        lines.append("")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    ]
    pages = []
    for start in range(0, len(lines), 48):
        page = len(objects) + 1
        pages.append(f"{page} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page + 1} 0 R >>".encode()
        )
        stream = bytearray(b"BT /F1 10 Tf 54 738 Td 14 TL\n")
        for line in lines[start:start + 48]:
            escaped = line.encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
            stream.extend(b"(" + escaped + b") Tj T*\n")
        stream.extend(b"ET\n")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream")
    objects[1] = f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(pages)}] >>".encode()

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(pdf)


class Tools:
    async def create_pdf(self, text: str = "", filename: str = "document.pdf",
                         __request__=None, __user__=None, __event_emitter__=None) -> str:
        """
        Create a downloadable PDF containing plain text. For a blank PDF, pass empty text.
        :param text: Complete plain-text document to print, or empty text for a blank page.
        :param filename: Suggested output filename, such as notes.pdf.
        """
        from open_webui.models.users import Users
        from open_webui.routers.files import upload_file_handler
        from starlette.datastructures import Headers, UploadFile

        if not __request__ or not __user__ or not __user__.get("id"):
            return "PDF export requires a signed-in Open WebUI chat."
        user = await Users.get_user_by_id(__user__["id"])
        if user is None:
            return "PDF export could not identify the file owner."
        if filename.lower().endswith(".pdf"):
            filename = filename[:-4]
        name = (re.sub(r"[^A-Za-z0-9_-]+", "-", filename[:80]).strip("-_") or "document") + ".pdf"
        try:
            content = _pdf(text)
        except ValueError as error:
            return str(error)

        upload = UploadFile(BytesIO(content), filename=name, size=len(content),
                            headers=Headers({"content-type": "application/pdf"}))
        file = await upload_file_handler(__request__, upload, metadata=None,
                                         process=False, process_in_background=False, user=user)
        file_id = file["id"] if isinstance(file, dict) else file.id
        url = f"/api/v1/files/{file_id}/content?attachment=true"
        if __event_emitter__:
            await __event_emitter__({"type": "files", "data": {"files": [
                {"type": "file", "id": file_id, "name": name, "url": url}
            ]}})
        return f"PDF created. [Download {name}]({url})"
