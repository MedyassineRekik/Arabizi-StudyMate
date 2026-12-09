
def process_documents(documents):
    processed = []

    for document in documents:
        content = document.get("content") or document.get(
            "explanation_arabizi", ""
        )

        title = document.get("title", "")
        keywords = document.get("keywords", [])
        themes = document.get("themes", [])

        searchable_text = " ".join([
            str(title),
            str(content),
            " ".join(map(str, keywords)),
            " ".join(map(str, themes))
        ]).strip()

        if not searchable_text:
            continue

        processed.append({
            "id": document["doc_id"],
            "text": searchable_text,
            "content": str(content),
            "title": str(title),
            "category": document.get("category", "general"),
            "compatible_intents": document.get(
                "compatible_intents", []
            ),
            "compatible_emotions": document.get(
                "compatible_emotions", []
            ),
            "source": document.get("source", ""),
            "source_file": document.get("_source_file", ""),
            "metadata": document
        })

    return processed
