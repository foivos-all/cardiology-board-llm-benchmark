"""The one prompt used for every model and every arm.

The reply must end with "Answer: <letter>". Models that reason before answering
do not reliably obey "reply with only the letter", so the letter is asked for on
a final line instead and read from there.

With retrieval, the passages are offered as reference material to use if
relevant, rather than as the basis the answer must rest on.
"""

import base64

SYSTEM = "You are taking a cardiology board examination. Answer the multiple-choice question."

FINAL_LINE = "End your reply with a final line in exactly this format:\nAnswer: <letter>"


def _image_part(path):
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def mcq_messages(item, image_dir, context=""):
    """Chat messages for one question: text first, then its figures in caption order.

    item: a record from mcq.json. image_dir: Path holding its PNGs.
    """
    opts = "\n".join(
        f"{k}. {v}" if v else f"{k}. (image: Option {k})"
        for k, v in sorted(item["options"].items())
    )
    text = f"Question:\n{item['question']}\n\nOptions:\n{opts}\n\n"

    n_fig = len(item["figures"])
    if n_fig:
        text += "The figure referred to in the question is attached.\n\n" if n_fig == 1 else \
                f"The {n_fig} figures referred to in the question are attached, in order.\n\n"
    if item["option_images"]:
        text += "The answer options shown as images are attached, each labelled with its letter.\n\n"
    if context:
        text += (
            "Reference material follows. It may or may not be relevant to the question; "
            "use it only where it helps.\n\n"
            f"{context}\n\n"
        )
    # The answer-format instruction always comes last, after any images. Some
    # providers join text parts with no separator, so an instruction followed
    # by a caption read as "Answer: <letter>Figure 1" (seen in the pilot).
    content = [{"type": "text", "text": text.rstrip() + "\n"}]
    for i, fig in enumerate(item["figures"], 1):
        content.append({"type": "text", "text": f"\n[{fig['caption'] or f'Figure {i}'}]\n"})
        content.append(_image_part(image_dir / fig["file"]))
    for letter, opt in sorted(item["option_images"].items()):
        content.append({"type": "text", "text": f"\n[Option {letter}]\n"})
        content.append(_image_part(image_dir / opt["file"]))
    content.append({"type": "text", "text": "\n" + FINAL_LINE})

    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
