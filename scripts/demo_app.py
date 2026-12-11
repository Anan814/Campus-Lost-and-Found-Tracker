#!/usr/bin/env python3
"""Gradio demo: search lost items by a description or by a photo.

    python scripts/demo_app.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demo_search import MODEL_LABELS, DemoSearch


def _intro(n: int) -> str:
    return f"""
# Campus Lost-and-Found
Search the **{n}** items by words or by a picture. If you found something, add a photo so someone else can search for it.

Text search uses CLIP. Photo search can use ResNet-50 or CLIP. Neither model is trained on these photos.
"""


def build_app(demo: DemoSearch) -> gr.Blocks:
    models = demo.available_models()
    samples = demo.sample_queries(limit=12)
    sample_choices = [(row["label"], row["rel_path"]) for row in samples]
    by_rel = {row["rel_path"]: row for row in samples}
    default_model = "resnet50" if "resnet50" in models else models[0]
    n = demo.gallery_size(default_model)

    def run(image, model, k, true_item_id, place, when):
        if image is None:
            raise gr.Error("Add a found-item photo, or pick a sample query.")
        if isinstance(image, Image.Image):
            pil = image
        else:
            pil = Image.open(image).convert("RGB")
        out = demo.search(
            pil,
            model=model,
            k=int(k),
            true_item_id=true_item_id or None,
            location=place or "",
            found_on=when or "",
        )
        gallery = [(hit.abs_path, hit.caption) for hit in out.hits]
        return out.to_markdown(), gallery

    def on_sample(rel_path, model, k, place, when):
        if not rel_path:
            return None, None, "Pick a sample query or upload a photo.", []
        row = by_rel[rel_path]
        image = Image.open(row["path"]).convert("RGB")
        summary, gallery = run(image, model, k, row["item_id"], place, when)
        return image, row["item_id"], summary, gallery

    def on_upload():
        return None

    def run_text(query, k, place, when):
        try:
            out = demo.search_text(query, k=int(k), location=place or "", found_on=when or "")
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        gallery = [(hit.abs_path, hit.caption) for hit in out.hits]
        return out.to_markdown(), gallery

    def add_found(image, description, place, found_date):
        if image is None:
            raise gr.Error("Add a photo of the item you found.")
        try:
            added = demo.add_found_item(image, description, place or "", found_date or "")
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        where = f" It was found at {added['location']}." if added["location"] else ""
        message = (
            f"**Saved {added['item_id']}.** Other people can now search for "
            f"**{added['description']}** by those words or by a similar photo.{where} "
            f"Date saved: **{added['found_on']}**. "
            f"The lost-and-found now has **{added['gallery_size']}** photos."
        )
        return message, _intro(added["gallery_size"]), None, "", "", ""

    with gr.Blocks(title="Campus Lost-and-Found") as app:
        header = gr.Markdown(_intro(n))
        known_id = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                query = gr.Textbox(
                    label="Search by words",
                    placeholder="water bottle",
                    lines=1,
                )
                text_btn = gr.Button("Search by text", variant="primary")
                image = gr.Image(
                    type="pil",
                    label="Or upload a picture of the item",
                    sources=["upload", "clipboard"],
                )
                sample = gr.Dropdown(
                    choices=sample_choices,
                    label="Or try a saved example photo",
                    value=None,
                )
                model = gr.Dropdown(
                    choices=[(MODEL_LABELS[name], name) for name in models],
                    value=default_model,
                    label="Photo encoder",
                )
                k = gr.Slider(1, 10, value=5, step=1, label="How many matches")
                place = gr.Textbox(
                    label="Narrow by place (optional)",
                    placeholder="library",
                    lines=1,
                )
                when = gr.Textbox(
                    label="Narrow by date (optional)",
                    placeholder="2026-12-08",
                    lines=1,
                )
                search_btn = gr.Button("Search by photo")
            with gr.Column(scale=2):
                summary = gr.Markdown("Results appear here.")
                gallery = gr.Gallery(
                    label="Ranked lost-item photos",
                    columns=3,
                    height=480,
                    object_fit="contain",
                    allow_preview=True,
                    interactive=False,
                )

        text_btn.click(run_text, inputs=[query, k, place, when], outputs=[summary, gallery])
        query.submit(run_text, inputs=[query, k, place, when], outputs=[summary, gallery])
        search_btn.click(
            run,
            inputs=[image, model, k, known_id, place, when],
            outputs=[summary, gallery],
        )
        sample.change(
            on_sample,
            inputs=[sample, model, k, place, when],
            outputs=[image, known_id, summary, gallery],
        )
        image.upload(on_upload, outputs=known_id)

        with gr.Accordion("I found an item", open=False):
            gr.Markdown(
                "Upload a photo and a short description. It is saved into the gallery "
                "right away, and later searches can return it."
            )
            found_image = gr.Image(
                type="pil",
                label="Photo of the item you found",
                sources=["upload", "clipboard"],
            )
            found_text = gr.Textbox(
                label="What is it?",
                placeholder="white water bottle",
                lines=1,
            )
            found_place = gr.Textbox(
                label="Where did you find it?",
                placeholder="library, second floor",
                lines=1,
            )
            found_date = gr.Textbox(
                label="When did you find it? Leave blank to use today.",
                placeholder="2026-12-08",
                lines=1,
            )
            add_btn = gr.Button("Add to the lost-and-found", variant="primary")
            add_status = gr.Markdown()
            add_btn.click(
                add_found,
                inputs=[found_image, found_text, found_place, found_date],
                outputs=[add_status, header, found_image, found_text, found_place, found_date],
            )
        app.load(lambda: _intro(demo.gallery_size(default_model)), outputs=header)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the lost-and-found demo")
    parser.add_argument("--device", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Skip loading ResNet-50 before the server starts",
    )
    args = parser.parse_args()

    demo = DemoSearch(device=args.device)
    if not args.no_preload:
        for name in ("clip", "resnet50"):
            if name in demo.available_models():
                demo.preload(name)
    demo.encode_pending_submissions()
    app = build_app(demo)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(demo.root)],
        show_error=True,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
