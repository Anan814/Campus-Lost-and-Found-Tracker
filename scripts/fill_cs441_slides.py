"""Fill the official CS441 Final Project PPTX template with project content.

REFERENCE ONLY — course forbids submitting AI-generated slides.
"""

from __future__ import annotations

import os
import shutil

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches, Pt

TEMPLATE = (
    r"C:\Users\Administrator\AppData\Local\Cursor\AgentStores"
    r"\cursor_agent_stores\bc-cfeb6eaa-d016-4a2c-be74-184b96479297"
    r"\files\uploads\CS 441 - Final Project Template.pptx"
)
OUT_STORE = (
    r"C:\Users\Administrator\AppData\Local\Cursor\AgentStores"
    r"\cursor_agent_stores\bc-cfeb6eaa-d016-4a2c-be74-184b96479297"
    r"\files\docs\CS441_LostAndFound_slides.pptx"
)
OUT_LOCAL = (
    r"C:\Users\Administrator\Documents\Artifical_Intelligence"
    r"\Campus_Lost_and_Found\docs\CS441_LostAndFound_slides.pptx"
)
PLOTS = (
    r"C:\Users\Administrator\Documents\Artifical_Intelligence"
    r"\Campus_Lost_and_Found\artifacts\results\plots"
)
OWN_BARS = os.path.join(PLOTS, "overall_bars_own_photo_both.png")
OWN_TOP3 = os.path.join(PLOTS, "top3_vs_n_own_photo_both.png")
INFLATED = os.path.join(PLOTS, "overall_bars_both.png")

DISCLAIMER = (
    "REFERENCE — edit by hand before Gradescope; "
    "course forbids submitting AI-generated slides/video."
)


def _set_paragraph_text(paragraph, text, level=0, font_size=None):
    """Overwrite a paragraph's text while keeping one run when possible."""
    if paragraph.runs:
        paragraph.runs[0].text = text
        for r in paragraph.runs[1:]:
            r.text = ""
    else:
        run = paragraph.add_run()
        run.text = text
    paragraph.level = level
    if font_size is not None and paragraph.runs:
        paragraph.runs[0].font.size = Pt(font_size)


def set_placeholder_text(shape, lines, font_size=None):
    """Replace text-frame content with lines (str or (level, str))."""
    tf = shape.text_frame
    norm = []
    for item in lines:
        if isinstance(item, tuple):
            norm.append(item)
        else:
            norm.append((0, item))

    existing = list(tf.paragraphs)
    for i, (level, text) in enumerate(norm):
        if i < len(existing):
            p = existing[i]
        else:
            p = tf.add_paragraph()
        _set_paragraph_text(p, text, level=level, font_size=font_size)

    # Clear leftover template paragraphs (keep XML nodes; empty text)
    for p in list(tf.paragraphs)[len(norm) :]:
        _set_paragraph_text(p, "", level=0, font_size=font_size)


def clear_pictures(slide):
    sp_tree = slide.shapes._spTree
    to_remove = []
    for shape in slide.shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            to_remove.append(shape._element)
    for el in to_remove:
        sp_tree.remove(el)


def text_shapes(slide):
    return [s for s in slide.shapes if s.has_text_frame]


def is_page_number(shape):
    t = shape.text_frame.text.strip()
    return "‹#" in t or t in {"#", "‹#›"}


def content_placeholder(slide):
    cands = [s for s in text_shapes(slide) if not is_page_number(s)]
    if not cands:
        return None, None
    cands_sorted = sorted(cands, key=lambda s: s.top)
    title = cands_sorted[0]
    content = None
    for s in cands_sorted[1:]:
        if s.height > 2000000 or s.top > title.top + 500000:
            content = s
            break
    if content is None and len(cands_sorted) > 1:
        content = cands_sorted[-1]
    return title, content


def fill_section_divider(slide, lines):
    for sh in text_shapes(slide):
        if is_page_number(sh):
            continue
        set_placeholder_text(sh, lines)


def main():
    prs = Presentation(TEMPLATE)

    # ---- SLIDE 1: Title ----
    s = prs.slides[0]
    shapes_sorted = sorted(text_shapes(s), key=lambda x: x.top)
    set_placeholder_text(shapes_sorted[0], ["Campus Lost-and-Found Tracker"])
    set_placeholder_text(
        shapes_sorted[1],
        [
            "Anan Rahman (arahm21)",
            "CS 441 Applied Machine Learning · Fall 2026",
            "Found photo → ranked lost-item matches",
        ],
    )
    notes_slide = s.notes_slide
    notes_slide.notes_text_frame.text = (
        DISCLAIMER
        + "\n\nScript: introduce name + one-sentence project "
        "(image embeddings → ranked gallery)."
    )
    footer = s.shapes.add_textbox(Inches(0.3), Inches(7.1), Inches(12.5), Inches(0.35))
    fp = footer.text_frame.paragraphs[0]
    run = fp.add_run()
    run.text = DISCLAIMER
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

    # ---- SLIDE 2: Problem Definition section ----
    fill_section_divider(
        prs.slides[1],
        [
            "1. Problem Definition",
            "",
            "Time: ≤ 1 minute",
            "",
            "Motivation · users · why ML",
        ],
    )

    # ---- SLIDE 3: Motivation ----
    s = prs.slides[2]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Motivation"])
    set_placeholder_text(
        content,
        [
            "Campus lost-and-found is scattered across chats and social posts",
            "App idea: photograph a found item → short ranked list of likely owners",
            "Users: campus students (lose or find something)",
            "False positives are cheap; missing the true owner is the real failure",
            "Why ML: same object looks different across phones, angles, lighting, backgrounds",
        ],
        font_size=18,
    )

    # ---- SLIDE 4: Approach section ----
    fill_section_divider(
        prs.slides[3],
        [
            "2. Approach",
            "",
            "Time: 2–3 minutes",
            "",
            "ML I/O · data · baseline vs proposed",
        ],
    )

    # ---- SLIDE 5: ML I/O ----
    s = prs.slides[4]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Machine Learning Task (Inputs / Outputs)"])
    set_placeholder_text(
        content,
        [
            "In: found-item photo (± optional text, category / place / date)",
            "Out: ranked gallery lost-item reports + cosine similarity scores",
            "Pipeline: Query image → frozen encoder embedding → L2-normalize → cosine NN",
            "Success bar: true match in Top-3 ≈ 80% at a stated gallery size N",
            "Metrics: Top-k retrieval accuracy, MRR — always report N",
        ],
        font_size=17,
    )

    # ---- SLIDE 6: Baseline vs Proposed ----
    s = prs.slides[5]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Baseline vs Proposed"])
    set_placeholder_text(
        content,
        [
            "Baseline: ResNet-50 (ImageNet) pooled embedding + cosine nearest-neighbor",
            "Proposed: CLIP ViT-B/32 vision encoder (image-only first), same retrieval protocol",
            "Both: frozen pretrained encoders (not trained from scratch); L2-normalize before cosine",
            "Metadata (place/date): optional post-retrieve ablation — not the core model",
            "Fair comparison: same gallery index, same Top-k / MRR metrics",
        ],
        font_size=17,
    )

    # ---- SLIDE 7: Data ----
    s = prs.slides[6]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Data (self-designed eval — not a Kaggle benchmark)"])
    set_placeholder_text(
        content,
        [
            "Gallery N = 241 (Wikimedia curated + 9 own everyday items)",
            "Roles: labeled items, hard look-alikes, distractors",
            "Own set: 13 found queries (genuine second views from phone)",
            "Limitation: many web queries are center crops of the same photo → artificially easy",
            "Honest eval = own multi-view phone photos (still short of ~50 items × 2–4 views)",
        ],
        font_size=17,
    )

    # ---- SLIDE 8: Results section ----
    fill_section_divider(
        prs.slides[7],
        [
            "3. Results",
            "",
            "Time: 1–2 minutes",
            "",
            "Own-photo metrics · crop caveat · failure case",
        ],
    )

    # ---- SLIDE 9: Results + plots ----
    s = prs.slides[8]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Results — own phone photos (honest)"])
    set_placeholder_text(
        content,
        [
            "Gallery N = 241 · 13 own found queries (9 objects)",
            "ResNet-50: Top-1 0.923 · Top-3 0.923 · MRR ≈ 0.926",
            "CLIP ViT-B/32: Top-1 0.846 · Top-3 0.923 · MRR ≈ 0.886",
            "Both: 12 / 13 in Top-3 → clears ~80% bar on this small set",
            "Not a large-scale claim — promising PoC only",
            "Plots on next analysis / numbers slides (own-photo preferred)",
        ],
        font_size=16,
    )

    # ---- SLIDE 10: Analysis ----
    s = prs.slides[9]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Analysis — crop caveat & failure case"])
    # Upper bullets only; inflated plot sits lower-right without covering text
    set_placeholder_text(
        content,
        [
            "Caveat: combined/web crop Top-3 ≈ 0.994 — PROVISIONAL / INFLATED (near-duplicate queries)",
            "Do not treat crop metrics as proof the problem is solved",
            "Failure: calculator back view — ResNet ≈ rank 31, CLIP ≈ rank 57",
            "Same item front view: rank 1 for both → appearance change still breaks retrieval",
            "Optional: category+date filter can recover some misses; place fields still sparse",
        ],
        font_size=15,
    )
    if os.path.isfile(INFLATED):
        s.shapes.add_picture(INFLATED, Inches(7.4), Inches(4.6), width=Inches(5.0))

    # ---- SLIDE 11: Conclusion ----
    s = prs.slides[10]
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Conclusions and Takeaways"])
    set_placeholder_text(
        content,
        [
            "PoC works for genuine second-view campus photos at N = 241",
            "At Top-3, ResNet ≈ CLIP on this small own set — do not claim CLIP is clearly better yet",
            "Always report gallery size N; prefer own-photo metrics over crop tables",
            "Next: more real multi-view photos, fewer crop shortcuts, richer place/date metadata",
            "Ship path: ResNet or CLIP photo (± text) search in Gradio, with N always stated",
        ],
        font_size=16,
    )

    # ---- SLIDE 12: Demo section ----
    fill_section_divider(
        prs.slides[11],
        [
            "4. Demo (optional)",
            "",
            "Time: Extra ≤ 1 minute",
            "",
            "Do not exceed 6 mins with demo (5 mins without).",
        ],
    )

    # ---- SLIDE 13: Demo cue ----
    s = prs.slides[12]
    clear_pictures(s)
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Live Demo Cue (Gradio)"])
    set_placeholder_text(
        content,
        [
            "Run: python scripts/demo_app.py → http://127.0.0.1:7860",
            'Text search: "white water bottle" (CLIP)',
            "Photo search: own found sample + ResNet-50 or CLIP → ranked scores",
            "Optional: Narrow by place/date after visual score",
            "Switch to browser screen share after this card — stop before 6:00",
        ],
        font_size=17,
    )

    # ---- SLIDE 14: I/O example ----
    s = prs.slides[13]
    clear_pictures(s)
    title, content = content_placeholder(s)
    set_placeholder_text(title, ["Example: input → top-3"])
    set_placeholder_text(
        content,
        [
            "Query: real second-view phone photo (not a crop of the gallery image)",
            "Search with ResNet-50 or CLIP against gallery N = 241",
            "Show ranks 1–3 + cosine scores; prefer a success case (bottle / backpack / glasses)",
            "During recording: use Gradio screenshot or live search for one own query",
            "Point out the true match appearing in the top-3",
        ],
        font_size=17,
    )

    # ---- SLIDE 15: Own-photo plots + numbers ----
    s = prs.slides[14]
    clear_pictures(s)
    title, _content = content_placeholder(s)
    if title is not None:
        set_placeholder_text(
            title,
            ["Own-photo results plots — N=241 · Top-3=0.923 (12/13)"],
        )
    # Caption strip
    box = s.shapes.add_textbox(Inches(0.4), Inches(1.7), Inches(12.2), Inches(0.7))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = (
        "ResNet Top-1 0.923 · CLIP Top-1 0.846 · "
        'Crop/combined Top-3 ≈ 0.994 is provisional/inflated only'
    )
    for r in p.runs:
        r.font.size = Pt(14)
    if os.path.isfile(OWN_BARS):
        s.shapes.add_picture(OWN_BARS, Inches(0.35), Inches(2.45), width=Inches(6.1))
    if os.path.isfile(OWN_TOP3):
        s.shapes.add_picture(OWN_TOP3, Inches(6.55), Inches(2.45), width=Inches(6.1))

    # ---- SLIDE 16: Thanks ----
    fill_section_divider(
        prs.slides[15],
        [
            "Thank you.",
            "",
            "Anan Rahman (arahm21) · CS 441 · Campus Lost-and-Found Tracker",
            "Code + data links in the written report",
            "",
            "REFERENCE deck — rebuild by hand in the official Google template before Gradescope.",
        ],
    )

    os.makedirs(os.path.dirname(OUT_STORE), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_LOCAL), exist_ok=True)
    prs.save(OUT_STORE)
    shutil.copy2(OUT_STORE, OUT_LOCAL)
    print("Saved:", OUT_STORE)
    print("Saved:", OUT_LOCAL)
    print("size_store", os.path.getsize(OUT_STORE))
    print("size_local", os.path.getsize(OUT_LOCAL))
    print("plots_embedded", os.path.isfile(OWN_BARS), os.path.isfile(OWN_TOP3), os.path.isfile(INFLATED))


if __name__ == "__main__":
    main()
