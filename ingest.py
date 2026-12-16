
import hashlib
from pathlib import Path

from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vector_store import get_vector_store


DATA_DIR = Path("data")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def resolve_element(reference, structure):
    parts = reference.lstrip("#/").split("/")

    collection_name = parts[0]
    index = int(parts[1])

    return structure[collection_name][index]


def extract_structured_content(pdf_path):
    """Extract ordered PDF content with section and page metadata."""

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))

    structure = result.document.export_to_dict()
    body_elements = structure.get("body", {}).get("children", [])

    extracted_documents = []

    current_section = "Uncategorized"
    in_references = False

    reference_headings = {
        "references",
        "bibliography",
        "works cited",
        "literature cited",
    }

    for position, child in enumerate(body_elements):

        element = resolve_element(child["$ref"], structure)

        label = element.get("label", "unknown")
        content_layer = element.get("content_layer", "body")

        # Ignore page headers, footers and other furniture.
        if content_layer == "furniture":
            continue

        # Update the current section when a heading is encountered.
        if label == "section_header":

            heading = element.get("text", "").strip()

            if not heading:
                continue

            normalized_heading = heading.lower().strip()

            in_references = normalized_heading in reference_headings
            current_section = heading

            continue

        extracted_items = []

        def collect_text(reference):

            item = resolve_element(reference, structure)

            item_label = item.get("label", "unknown")

            if item.get("content_layer") == "furniture":
                return

            if item_label == "section_header":
                return

            item_text = item.get("text") or item.get("orig") or ""

            item_provenance = item.get("prov", [])

            item_page_number = (
                item_provenance[0].get("page_no")
                if item_provenance
                else None
            )

            if item_text.strip():
                extracted_items.append(
                    (item_label, item_text.strip(), item_page_number)
                )

            for nested_child in item.get("children", []):
                collect_text(nested_child["$ref"])

        collect_text(child["$ref"])

        for item_label, item_text, item_page_number in extracted_items:

            if not item_text.strip():
                continue

            content_type = (
                "reference"
                if in_references
                else "research"
            )

            extracted_documents.append(
                Document(
                    page_content=item_text,
                    metadata={
                        "section": current_section,
                        "content_type": content_type,
                        "page_number": item_page_number,
                        "document_id": pdf_path.stem,
                        "element_type": item_label,
                        "element_position": position,
                    },
                )
            )

    if not extracted_documents:
        raise ValueError("No structured content was extracted.")

    return extracted_documents


def create_chunks(documents):
    """Group related research elements before splitting them into chunks."""

    grouped_documents = []

    current_group = []
    current_section = None
    current_page = None
    current_content_type = None
    current_metadata = None

    def save_group():

        if not current_group:
            return

        section_heading = current_metadata.get(
            "section", "Uncategorized"
        )

        # Include the section heading in the actual embedded text.
        grouped_text = (
            f"Section: {section_heading}\n\n"
            + "\n\n".join(current_group)
        )

        grouped_documents.append(
            Document(
                page_content=grouped_text,
                metadata=current_metadata.copy(),
            )
        )

    for doc in documents:

        section = doc.metadata.get("section", "Uncategorized")
        page_number = doc.metadata.get("page_number")
        content_type = doc.metadata.get("content_type", "research")

        # Keep each reference entry separate.
        if content_type == "reference":

            save_group()

            current_group = []
            current_section = None
            current_page = None
            current_content_type = None
            current_metadata = None

            grouped_documents.append(
                Document(
                    page_content=doc.page_content,
                    metadata=doc.metadata.copy(),
                )
            )

            continue

        # Group research elements from the same section and page.
        group_changed = (
            current_group
            and (
                section != current_section
                or page_number != current_page
                or content_type != current_content_type
            )
        )

        if group_changed:
            save_group()
            current_group = []

        if not current_group:

            current_section = section
            current_page = page_number
            current_content_type = content_type

            current_metadata = doc.metadata.copy()

        current_group.append(doc.page_content)

    # Save the final group.
    save_group()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        length_function=len,
        strip_whitespace=True,
        add_start_index=True,
    )

    return splitter.split_documents(grouped_documents)


def ingest_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    # Validate the PDF file.
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    print("\nExtracting structured PDF content...")

    documents = extract_structured_content(pdf_path)

    print(f"Extracted elements: {len(documents)}")

    print("\nGrouping content and creating chunks...")

    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No chunks were created.")

    chunk_ids = []

    for index, chunk in enumerate(chunks):

        chunk_id = hashlib.sha256(
            f"{pdf_path.stem}:{index}".encode("utf-8")
        ).hexdigest()

        chunk.metadata["chunk_index"] = index

        chunk_ids.append(chunk_id)

    vector_store = get_vector_store()

    # Remove previously stored chunks for this document.
    vector_store.delete(
        where={"document_id": pdf_path.stem}
    )

    # Store the newly processed chunks.
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids,
    )

    reference_chunks = sum(
        1
        for chunk in chunks
        if chunk.metadata.get("content_type") == "reference"
    )

    print("\nIngestion completed successfully!")
    print(f"Paper: {pdf_path.name}")
    print(f"Extracted elements: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Reference chunks: {reference_chunks}")
    print(f"Research chunks: {len(chunks) - reference_chunks}")

    return {
        "document_id": pdf_path.stem,
        "filename": pdf_path.name,
        "extracted_elements": len(documents),
        "total_chunks": len(chunks),
        "reference_chunks": reference_chunks,
        "research_chunks": len(chunks) - reference_chunks,
    }


def main():

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print("\nAvailable research papers:\n")

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"{index}. {pdf.name}")

    try:

        choice = int(input("\nSelect a paper: "))

        if not 1 <= choice <= len(pdf_files):
            print("Invalid selection.")
            return

        ingest_pdf(pdf_files[choice - 1])

    except ValueError as error:
        print(f"Invalid input or document: {error}")

    except Exception as error:
        print(f"Ingestion failed: {error}")


if __name__ == "__main__":
    main()
