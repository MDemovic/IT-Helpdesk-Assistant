import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_text_splitters import ExperimentalMarkdownSyntaxTextSplitter

from . import DATA_DIR, PROJECT_ROOT

FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)")
EXTRA_LINE_BREAKS = str.maketrans(dict.fromkeys("\v\f\x1c\x1d\x1e\x85\u2028\u2029", " "))


def heading_text(line, prefix):
    if not line.startswith(prefix):
        return None

    text = line[len(prefix):]
    if not text or text[0] not in (" ", "\t"):
        return None

    text = text.lstrip(" \t")
    if not text or text[0].isspace():
        return None
    return text.rstrip()


def splitter_input(lines):
    # Mask fenced code in the scan while keeping its original line numbers.
    scan_lines = []
    open_fence = None
    for line in lines:
        fence_match = FENCE_PATTERN.match(line)
        if fence_match:
            marker, trailing_text = fence_match.groups()
            if open_fence is None:
                open_fence = marker
            elif marker.startswith(open_fence) and not trailing_text.strip():
                open_fence = None
            scan_lines.append("")
            continue
        if open_fence is not None:
            scan_lines.append("")
            continue
        if line.startswith("##\t"):
            line = "## " + line[3:]
        # LangChain splits on Unicode separators that do not count as source lines.
        scan_lines.append(line.translate(EXTRA_LINE_BREAKS))
    return "\n".join(scan_lines)


def find_section_headings(lines):
    scan = splitter_input(lines)
    splitter = ExperimentalMarkdownSyntaxTextSplitter([("##", "heading")], strip_headers=False)
    headings = []
    cursor = 0
    for block in splitter.split_text(scan):
        start = scan.find(block.page_content, cursor)
        if start == -1:
            raise ValueError("Splitter text does not align with the source lines")
        cursor = start + len(block.page_content)
        if not block.page_content.startswith("## ") or "heading" not in block.metadata:
            continue
        line_index = scan.count("\n", 0, start)
        heading = heading_text(lines[line_index], "##")
        if heading:
            headings.append((line_index, heading))
    return headings


def markdown_sections(text, fallback_title):
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first_content = 0
    while first_content < len(lines) and not lines[first_content].strip():
        first_content += 1
    if first_content == len(lines):
        return fallback_title, []

    title = fallback_title
    body_start = first_content
    document_heading = heading_text(lines[first_content], "#")
    if document_heading is not None:
        title = document_heading
        body_start += 1

    headings = find_section_headings(lines)
    if not headings:
        headings.append((first_content, title))
    else:
        first_section_start = headings[0][0]
        if any(line.strip() for line in lines[body_start:first_section_start]):
            headings.insert(0, (first_content, title))

    sections = []
    for index, (start, name) in enumerate(headings):
        end = len(lines)
        if index + 1 < len(headings):
            end = headings[index + 1][0]
        while end > start and not lines[end - 1].strip():
            end -= 1

        # A zero-based exclusive end is also the one-based inclusive line number.
        metadata = {"heading": name, "start_line": start + 1, "end_line": end}
        content = "\n".join(lines[start:end])
        sections.append((metadata, content))
    return title, sections


def embedding_tokenizer():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    model = ONNXMiniLM_L6_V2()
    tokenizer_path = model.DOWNLOAD_PATH / model.EXTRACTED_FOLDER_NAME / "tokenizer.json"
    if not tokenizer_path.is_file():
        model(["Initialize the tokenizer."])
    tokenizer = model.tokenizer
    # Count the actual input before Chroma can truncate or pad it.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, model.max_tokens()


def build_chunks(directory, tokenizer, max_tokens):
    chunks = []
    directory = directory.resolve()
    for path in sorted(directory.rglob("*")):
        if path.suffix.casefold() != ".md" or not path.is_file():
            continue

        relative = path.relative_to(directory)
        id_prefix = relative.with_suffix("").as_posix()
        original = path.read_text(encoding="utf-8-sig")
        title, sections = markdown_sections(original, path.stem)
        source_path = path
        if path.is_relative_to(PROJECT_ROOT):
            source_path = path.relative_to(PROJECT_ROOT)

        for number, (section, content) in enumerate(sections, 1):
            embedding_input = f"{title}\n\n{content}"
            if len(tokenizer.encode(embedding_input).ids) > max_tokens:
                raise ValueError(
                    f"{path}:{section['start_line']}: {section['heading']!r} exceeds the "
                    f"{max_tokens}-token embedding limit with its title. Split it at a meaningful ## heading."
                )
            chunks.append({
                "id": f"{id_prefix}-{number:02d}",
                "source": {"path": source_path.as_posix(), "title": title, "sections": [section]},
                "content": content,
            })
    if len({chunk["id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Markdown paths produce duplicate chunk IDs")
    return chunks


def write_chunks(chunks, output_path):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output_path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(chunks, stream, indent=2, ensure_ascii=False)
            stream.write("\n")

        # Close the file before replacing the output so this also works on Windows.
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Generate a chunk JSON snapshot from Markdown.")
    parser.add_argument("--kb-dir", type=Path, default=PROJECT_ROOT / "knowledge_base")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "knowledge_base_chunks.auto.json")
    args = parser.parse_args()
    if not args.kb_dir.is_dir():
        parser.error(f"{args.kb_dir} is not a directory")
    try:
        tokenizer, max_tokens = embedding_tokenizer()
        chunks = build_chunks(args.kb_dir, tokenizer, max_tokens)
        write_chunks(chunks, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(chunks)} chunks to {args.output}.")


if __name__ == "__main__":
    main()
