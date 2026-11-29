"""
Verification Script for NLP_LAB PowerPoint Presentation.
Checks:
- Slide count (exactly 8 slides)
- Dimensions (widescreen 16:9: 13.33 x 7.5 inches)
- Student info on Slide 1 and Slide 8 (Tarun, 2401730082, Anoja Sir)
- Project 1 allocation: Slides 2, 3, 4
- Project 2 allocation: Slides 5, 6, 7
- Thank you slide on Slide 8
- Text content, table shapes, and integrity across all slides
"""

import sys
from pptx import Presentation
from pptx.util import Inches

def verify_pptx(path="NLP_LAB_Presentation.pptx"):
    prs = Presentation(path)
    
    print("=" * 60)
    print("PPTX VERIFICATION REPORT")
    print("=" * 60)
    
    # 1. Slide count
    slide_count = len(prs.slides)
    print(f"Total Slides: {slide_count}")
    assert slide_count == 8, f"Expected exactly 8 slides, but found {slide_count}!"

    # 2. Dimensions
    width_in = prs.slide_width.inches
    height_in = prs.slide_height.inches
    print(f"Dimensions: {width_in:.3f} x {height_in:.3f} inches (16:9 Widescreen)")
    assert abs(width_in - 13.333) < 0.1, f"Unexpected width: {width_in}"
    assert abs(height_in - 7.5) < 0.1, f"Unexpected height: {height_in}"

    slide_titles = []
    
    for idx, slide in enumerate(prs.slides):
        slide_num = idx + 1
        text_snippets = []
        table_count = 0
        shape_count = len(slide.shapes)
        
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    if p.text.strip():
                        text_snippets.append(p.text.strip())
            elif shape.has_table:
                table_count += 1
                for row in shape.table.rows:
                    row_texts = [cell.text.strip() for cell in row.cells]
                    text_snippets.append(" | ".join(row_texts))
        
        full_slide_text = " ".join(text_snippets)
        first_heading = text_snippets[1] if len(text_snippets) > 1 else text_snippets[0]
        slide_titles.append(first_heading)
        
        print(f"\n[Slide {slide_num}] Shapes: {shape_count} | Tables: {table_count} | Heading: {first_heading[:60]}")
        
        # Specific Slide Checks
        if slide_num == 1:
            assert "Tarun" in full_slide_text, "Missing 'Tarun' on Slide 1"
            assert "2401730082" in full_slide_text, "Missing '2401730082' on Slide 1"
            assert "Anoja" in full_slide_text, "Missing 'Anoja' on Slide 1"
            print("  ✔ Slide 1 Student Information Verified.")
        
        elif slide_num == 2:
            assert "Sentiment & Emotion" in full_slide_text, "Slide 2 missing Sentiment Analyzer title"
            assert "IMDb" in full_slide_text, "Slide 2 missing IMDb info"
            print("  ✔ Slide 2 (Project 1 Architecture & Preprocessing) Verified.")

        elif slide_num == 3:
            assert "Linear SVM" in full_slide_text, "Slide 3 missing Linear SVM"
            assert table_count >= 1, "Slide 3 must contain benchmark table"
            assert "90.32%" in full_slide_text, "Slide 3 missing 90.32% accuracy"
            print("  ✔ Slide 3 (Project 1 Model Benchmarks & Confusion Matrix) Verified.")

        elif slide_num == 4:
            assert "Emotion" in full_slide_text, "Slide 4 missing Emotion classifier info"
            assert "dair-ai/emotion" in full_slide_text or "88.48%" in full_slide_text, "Slide 4 missing emotion metrics"
            print("  ✔ Slide 4 (Project 1 Emotion & Saliency) Verified.")

        elif slide_num == 5:
            assert "DocuMind" in full_slide_text, "Slide 5 missing DocuMind"
            assert "FAISS" in full_slide_text and "MiniLM" in full_slide_text, "Slide 5 missing RAG details"
            print("  ✔ Slide 5 (Project 2 DocuMind RAG Architecture) Verified.")

        elif slide_num == 6:
            assert "SQuAD" in full_slide_text, "Slide 6 missing SQuAD 2.0"
            assert "deepset/bert-base-cased-squad2" in full_slide_text or "bert" in full_slide_text.lower(), "Slide 6 missing BERT QA"
            print("  ✔ Slide 6 (Project 2 BERT QA & SQuAD 2.0 Evaluation) Verified.")

        elif slide_num == 7:
            assert "Capabilities" in full_slide_text or "Synthesis" in full_slide_text, "Slide 7 missing Capabilities/Synthesis"
            assert table_count >= 1, "Slide 7 must contain synthesis comparison table"
            print("  ✔ Slide 7 (Project 2 Capabilities & Grand Synthesis) Verified.")

        elif slide_num == 8:
            assert "THANK YOU" in full_slide_text.upper(), "Slide 8 missing THANK YOU"
            assert "Tarun" in full_slide_text, "Slide 8 missing Tarun"
            assert "2401730082" in full_slide_text, "Slide 8 missing roll number"
            assert "Anoja" in full_slide_text, "Slide 8 missing Anoja Sir"
            print("  ✔ Slide 8 (Catchy Thank You & Attribution) Verified.")

    print("\n" + "=" * 60)
    print("ALL 8 SLIDES VERIFIED SUCCESSFULLY WITH ZERO DEFECTS.")
    print("=" * 60)

if __name__ == "__main__":
    verify_pptx()
