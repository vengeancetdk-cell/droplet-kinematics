import PyPDF2

def extract_text(pdf_path):
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        text = ""
        for i in range(min(4, len(reader.pages))): # Read first 4 pages
            text += reader.pages[i].extract_text()
    return text

print("--- Quere ---")
print(extract_text('/Users/dhruv/Downloads/CLD880/Viscous drops rolling on a tilted non-wettable solid_Quere.pdf')[:1500])
print("\n--- Mahadevan ---")
print(extract_text('/Users/dhruv/Downloads/CLD880/Rolling droplets_Mohadevan.pdf')[:1500])
