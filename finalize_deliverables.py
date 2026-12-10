import os
import sys

# Ensure required packages are available
try:
    import docx
except ImportError:
    print('docx not installed')
    sys.exit(1)

try:
    import pptx
except ImportError:
    print('pptx not installed')
    sys.exit(1)

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def add_page_number_footer(section):
    # Create a new footer paragraph with a PAGE field
    footer = section.footer
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.alignment = 1  # Center
    # Add "Page " text
    run = paragraph.add_run('Page ')
    # Insert PAGE field
    fldSimple = OxmlElement('w:fldSimple')
    fldSimple.set(qn('w:instr'), 'PAGE')
    run._r.append(fldSimple)
    # Add " of " and total pages field
    run2 = paragraph.add_run(' of ')
    fldSimple2 = OxmlElement('w:fldSimple')
    fldSimple2.set(qn('w:instr'), 'NUMPAGES')
    run2._r.append(fldSimple2)

def finalize_docx(docx_path):
    doc = Document(docx_path)
    for section in doc.sections:
        add_page_number_footer(section)
    doc.save(docx_path)
    print(f'DOCX finalized: {docx_path}')

from pptx import Presentation
from pptx.util import Inches, Pt

def add_slide_number(slide, number, total):
    left = Inches(9)  # near right edge
    top = Inches(7.0)  # bottom margin (slide height ~7.5in)
    width = Inches(1)
    height = Inches(0.3)
    textbox = slide.shapes.add_textbox(left, top, width, height)
    tf = textbox.text_frame
    p = tf.paragraphs[0]
    p.text = f"{number}/{total}"
    p.font.size = Pt(12)
    p.font.name = 'Calibri'
    p.alignment = 2  # right align

def finalize_pptx(pptx_path):
    prs = Presentation(pptx_path)
    total = len(prs.slides)
    for idx, slide in enumerate(prs.slides, start=1):
        # remove existing slide number placeholders if any (optional)
        add_slide_number(slide, idx, total)
    prs.save(pptx_path)
    print(f'PPTX finalized: {pptx_path}')

if __name__ == '__main__':
    base_dir = os.path.abspath(os.path.dirname(__file__))
    docx_file = os.path.join(base_dir, 'BTP_Phase1_Report_GP067.docx')
    pptx_file = os.path.join(base_dir, 'BTP_Phase1_Presentation_GP067.pptx')
    if not os.path.isfile(docx_file):
        print('DOCX file not found')
        sys.exit(1)
    if not os.path.isfile(pptx_file):
        print('PPTX file not found')
        sys.exit(1)
    finalize_docx(docx_file)
    finalize_pptx(pptx_file)
