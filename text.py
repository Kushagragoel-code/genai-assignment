from pypdf import PdfReader
from PIL import Image

reader = PdfReader()

for page in reader.pages:
    text = page.extract_text()
    print(text)

