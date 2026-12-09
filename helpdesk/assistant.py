import argparse
import json

import ollama
from chromadb.errors import NotFoundError

from . import PROJECT_ROOT
from .chunk import markdown_sections
from .github_status import GitHubStatusError, fetch_github_status
from .groundedness_judge import judge_claim
from .llm import local_client, model_request
from .retrieve import DEFAULT_COLLECTION, DEFAULT_DB_PATH, open_collection, retrieve
from .routing import route_question

SYSTEM_PROMPT = """Answer the question using the supplied evidence as reference data only.
Focus on what was asked. For a procedure, give the steps from the relevant
section in order. Skip unrelated procedures and troubleshooting.
For overall GitHub availability, report what the overall record says.
Distinguish a component issue or scheduled maintenance from a platform outage.
For a mixed question, answer both parts using their respective sources.
Return a JSON claims list. Give each claim concise text and copy the exact IDs
of its supporting records into source_ids. Keep citations out of the claim text.
Use an empty claims list only if the question cannot be answered from the evidence."""
STATUS_GUIDANCE = """
When asked whether GitHub is down, quote the overall description and attribute
it to GitHub Status. For example, "GitHub Status reports All Systems Operational."
Cite github:overall for the overall description. Include only relevant claims."""

ANSWER_FORMAT = {
    "type": "object",
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["text", "source_ids"],
                "properties": {
                    "text": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}
NO_ANSWER = "I don't have enough information in the knowledge base to answer that."
NO_EVIDENCE = "I don't have enough verified evidence to answer the full question."
OUT_OF_SCOPE = "I can help with company IT procedures and current public GitHub service status."


def section_context(matches):
    context, sources = [], {}
    for chunk_id, document, metadata in zip(
        matches["ids"][0], matches["documents"][0], matches["metadatas"][0]
    ):
        path = metadata["path"]
        try:
            original = (PROJECT_ROOT / path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue

        title = metadata["title"]
        _, original_sections = markdown_sections(original, title)
        original_by_line = {}
        for section_metadata, text in original_sections:
            original_by_line[section_metadata["start_line"]] = (section_metadata, text)

        stored_ranges = json.loads(metadata["sections"])
        _, indexed_sections = markdown_sections(document, title)
        if len(indexed_sections) != len(stored_ranges):
            continue

        paired_sections = zip(indexed_sections, stored_ranges)
        for number, (indexed_section, section) in enumerate(paired_sections, start=1):
            _, indexed_text = indexed_section
            heading = section["heading"]
            start = section["start_line"]
            end = section["end_line"]
            # The stored range and text must both match the original Markdown.
            if original_by_line.get(start) != (section, indexed_text):
                continue

            section_id = f"{chunk_id}:{number}"
            context.append({
                "id": section_id, "title": title, "heading": heading,
                "content": indexed_text, "source_type": "internal",
            })
            sources[section_id] = f"{path} | {heading} | lines {start}-{end}"
    return context, sources


def validate_answer(response, sources):
    if not isinstance(response, dict):
        raise ValueError("Expected a list of claims")
    claims = response.get("claims")
    if not isinstance(claims, list):
        raise ValueError("Expected a list of claims")
    if not claims:
        return NO_ANSWER, claims

    answer_lines = []
    citation_numbers = {}
    references = []
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValueError("Invalid claim")
        text = claim.get("text")
        source_ids = claim.get("source_ids")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing claim text or citations")
        if not isinstance(source_ids, list) or not source_ids:
            raise ValueError("Missing claim text or citations")
        if "[" in text or "]" in text:
            raise ValueError("Unexpected inline citation")

        for section_id in source_ids:
            if not isinstance(section_id, str) or section_id not in sources:
                raise ValueError("Unknown citation")

        markers = []
        unique_source_ids = dict.fromkeys(source_ids)
        for section_id in unique_source_ids:
            if section_id not in citation_numbers:
                number = len(references) + 1
                citation_numbers[section_id] = number
                references.append(f"[{number}] {sources[section_id]}")
            number = citation_numbers[section_id]
            markers.append(f"[{number}]")
        answer_lines.append(f"{text.strip()} {' '.join(markers)}")

    return "\n".join(answer_lines + ["", "Sources"] + references), claims


def verify_claims(client, claims, context):
    sections = {section["id"]: section["content"] for section in context}
    for claim in claims:
        cited = {section_id: sections[section_id] for section_id in claim["source_ids"]}
        if judge_claim(client, claim["text"], cited)["verdict"] != "supported":
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Answer a helpdesk question with Ollama.")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = parser.parse_args()

    question = input("Question: ").strip()
    if not question:
        return

    client = local_client()
    try:
        route = route_question(client, question)
    except Exception:
        print("I couldn't determine how to answer this question safely.")
        return
    if route == "OUT_OF_SCOPE":
        print(OUT_OF_SCOPE)
        return

    needs_internal = route in ("INTERNAL", "BOTH")
    needs_external = route in ("EXTERNAL", "BOTH")
    fallback = NO_ANSWER if route == "INTERNAL" else NO_EVIDENCE
    context, sources = [], {}
    if needs_internal:
        try:
            collection = open_collection(args.db_path, args.collection)
        except NotFoundError as error:
            parser.exit(1, f"{error}\n")
        context, sources = section_context(retrieve(collection, question))
        if not context:
            print(fallback)
            return
    if needs_external:
        try:
            external_context, external_sources = fetch_github_status()
        except GitHubStatusError:
            print("I couldn't retrieve verified GitHub Status data, so I can't answer the full question.")
            return
        context.extend(external_context)
        sources.update(external_sources)

    payload = json.dumps({"question": question, "route": route, "context": context}, ensure_ascii=False)
    prompt = SYSTEM_PROMPT if route == "INTERNAL" else SYSTEM_PROMPT + STATUS_GUIDANCE
    try:
        response = client.chat(
            **model_request(),
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": payload},
            ],
            format=ANSWER_FORMAT,
            options={"temperature": 0},
        )
    except ConnectionError:
        parser.exit(1, "Could not connect to Ollama. Start Ollama and try again.\n")
    except ollama.ResponseError as error:
        parser.exit(1, f"Ollama error: {error}\n")

    try:
        answer, claims = validate_answer(json.loads(response.message.content or ""), sources)
    except ValueError:
        print("I couldn't verify the citations for this answer.")
        return

    if not claims:
        print(fallback)
        return
    if route == "BOTH":
        cited_ids = set()
        for claim in claims:
            cited_ids.update(claim["source_ids"])
        cited_types = {entry["source_type"] for entry in context if entry["id"] in cited_ids}
        if cited_types != {"internal", "external"}:
            print(NO_EVIDENCE)
            return
    try:
        verified = verify_claims(client, claims, context)
    except Exception:
        print("I couldn't complete groundedness verification, so I can't provide a verified answer.")
        return

    if verified:
        print(answer)
    else:
        print(fallback)


if __name__ == "__main__":
    main()
