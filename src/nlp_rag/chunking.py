import json
from pathlib import Path

train_path = Path("data/raw/qasper-train-v0.3.json")

with train_path.open("r", encoding="utf-8") as file:
    papers = json.load(file)

# print("Type of papers", type(papers))
# print("Number of papers", len(papers))

chunks = []
for paper_id, paper in papers.items():
    paper_chunk_index = 0

    # store only the full_text
    for section_index, section in enumerate(paper["full_text"]):
        section_name = section["section_name"]
        paragraphs = section["paragraphs"]

        for paragraph_index, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue

            paragraph_id = f"{paper_id}::s{section_index:03d}::p{paragraph_index:03d}"

            chunk = {
                "chunk_id": paragraph_id,
                "paragraph_id": paragraph_id,
                "paper_id": paper_id,
                "paper_title": paper["title"],
                "split": "train",
                "section_index": section_index,
                "section_name": section_name,
                "paragraph_index": paragraph_index,
                "paper_chunk_index": paper_chunk_index,
                "text": paragraph,
                "retrieval_text": (
                    f"Section: {' > '.join(section_name)}\n\n{paragraph}"
                ),
                "source_type": "paragraph",
                "char_count": len(paragraph),
            }

            chunks.append(chunk)

    paper_chunk_index += 1
