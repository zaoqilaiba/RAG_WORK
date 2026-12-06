"""Programmatic layout QA for the generated PPTX."""

from pptx import Presentation

prs = Presentation("presentation/RAG_RAG_System_Pitch.pptx")
SW, SH = prs.slide_width, prs.slide_height

for idx, slide in enumerate(prs.slides, start=1):
    issues = []
    for shape in slide.shapes:
        if shape.left is None or shape.top is None:
            continue
        if shape.left < 0 or shape.top < 0:
            issues.append(f"negative pos: {shape.shape_type} {shape.left} {shape.top}")
        if shape.left + shape.width > SW + 10000 or shape.top + shape.height > SH + 10000:
            issues.append(
                f"out of bounds: {shape.shape_type} "
                f"L={shape.left/914400:.2f} T={shape.top/914400:.2f} "
                f"R={(shape.left+shape.width)/914400:.2f} B={(shape.top+shape.height)/914400:.2f}"
            )
        if shape.has_text_frame:
            txt = shape.text_frame.text.strip()
            if txt and ("xxxx" in txt.lower() or "lorem" in txt.lower()):
                issues.append(f"placeholder text: {txt[:40]}")
    print(f"Slide {idx}: {len(slide.shapes)} shapes, {len(issues)} issues")
    for issue in issues:
        print("  -", issue)
