from pypdf import PdfReader
from PIL import Image
from pytesseract import pytesseract
from pathlib import Path
path = Path()
output_folder=Path()
output_folder.mkdir(parents=True,exist_ok=True)
reader= PdfReader(path)
print("number of pages in pdf:",len(reader.pages))
print(("extracting images for {path} and savign to {output_folder}"))
with open(path, "w", encoding="utf-8") as file:
    for page in reader.pages:
        for images in page.images:
            text = pytesseract.image_to_string(Image.open(images))
            print(text)
            file.write(text)

print(f"T")
