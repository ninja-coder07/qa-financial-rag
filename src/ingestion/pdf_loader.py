import fitz  # PyMuPDF
import os

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()

    return text


def load_all_pdfs(input_dir):
    documents = []

    for file in os.listdir(input_dir):
        if file.endswith(".pdf"):
            path = os.path.join(input_dir, file)
            text = extract_text_from_pdf(path)

            documents.append({
                "file_name": file,
                "text": text
            })

    return documents