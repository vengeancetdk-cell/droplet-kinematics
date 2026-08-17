import Quartz
from CoreFoundation import NSURL

def extract_pdf_text(pdf_path):
    pdf_url = NSURL.fileURLWithPath_(pdf_path)
    pdf_doc = Quartz.CGPDFDocumentCreateWithURL(pdf_url)
    text = ""
    if pdf_doc is None: return "Failed"
    for i in range(1, min(5, Quartz.CGPDFDocumentGetNumberOfPages(pdf_doc) + 1)):
        page = Quartz.CGPDFDocumentGetPage(pdf_doc, i)
        # Quartz doesn't have a simple text extraction without CGPDFScanner, which is complex.
    return "Need CGPDFScanner"
print(extract_pdf_text('...'))
