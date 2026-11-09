"""Join hard-wrapped prose lines in Chinese Markdown.

English Markdown is often wrapped at ~80 columns; in Chinese that puts a newline in the middle
of a sentence, which reads as a broken line and looks wrong in source or in renderers that
preserve soft breaks. This joins the lines of each paragraph back into one, and joins the
continuation lines of list items back onto their bullet. Headings, tables, code fences and
image lines are left alone.

    python tools/reflow_markdown.py docs/主要贡献.md docs/给老师的一页材料.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or ch in "，。、；：（）「」《》！？—"


def glue(left: str, right: str) -> str:
    """Chinese needs no space; Latin words do."""
    if not left or not right:
        return left + right
    if is_cjk(left[-1]) or is_cjk(right[0]):
        return left + right
    return left + " " + right


def is_list(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith(("- ", "* ")) or (
        stripped[:1].isdigit() and stripped[1:3] in (". ", ") "))


def is_block(line: str) -> bool:
    stripped = line.strip()
    return (not stripped
            or stripped.startswith(("#", "|", ">", "```", "!"))
            or is_list(line))


def reflow(text: str) -> str:
    lines = text.split("\n")
    output: list[str] = []
    buffer: list[str] = []
    list_index: int | None = None
    in_code = False

    def flush() -> None:
        nonlocal list_index
        if not buffer:
            return
        merged = buffer[0]
        for piece in buffer[1:]:
            merged = glue(merged, piece)
        output.append(merged)
        buffer.clear()
        list_index = None

    def attach(piece: str) -> None:
        """Append a continuation line to the paragraph or list item it belongs to."""
        if buffer:
            buffer.append(piece)
        elif list_index is not None:
            output[list_index] = glue(output[list_index], piece)
        else:
            buffer.append(piece)

    for line in lines:
        if line.strip().startswith("```"):
            flush()
            in_code = not in_code
            output.append(line)
            continue
        if in_code:
            output.append(line)
            continue
        if not line.strip():
            flush()
            output.append(line)
            continue
        if is_list(line):
            flush()
            output.append(line.strip())
            list_index = len(output) - 1
            continue
        if is_block(line):
            flush()
            output.append(line)
            continue
        if line[:1].isspace() and (buffer or list_index is not None):
            attach(line.strip())          # indented continuation
        elif buffer:
            buffer.append(line.strip())
        else:
            buffer.append(line.strip())
    flush()
    return "\n".join(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        if not path.is_file():
            print(f"跳过（不存在）: {path}", file=sys.stderr)
            continue
        original = path.read_text(encoding="utf-8")
        updated = reflow(original)
        before, after = len(original.splitlines()), len(updated.splitlines())
        path.write_text(updated, encoding="utf-8")
        print(f"{path.name}: {before} -> {after} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
