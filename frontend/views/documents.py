"""!
@file documents.py
@brief Documents page: upload, status, inspection, deletion and re-indexing.
@author nitya
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError

## File extension -> MIME type sent with uploads (unknown extensions send an empty type).
MIME = {".pdf": "application/pdf", ".md": "text/markdown", ".markdown": "text/markdown", ".txt": "text/plain"}


def _upload(client: ApiClient) -> None:
    """!
    @brief Render the upload form, send the files for indexing and report the result per file.
    @param client API client.
    """
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "PDF, TXT or Markdown files", type=["pdf", "txt", "md", "markdown"], accept_multiple_files=True
        )
        c1, c2, c3 = st.columns([2, 2, 1])
        category = c1.text_input("Category (optional)")
        tags = c2.text_input("Tags (comma-separated, optional)")
        force = c3.checkbox("Force re-ingest", help="Re-index even if identical content already exists.")
        submitted = st.form_submit_button("Upload and index", type="primary")
    if not submitted or not files:
        return
    payload = [(f.name, f.getvalue(), MIME.get("." + f.name.rsplit(".", 1)[-1].lower(), "")) for f in files]
    with st.spinner(f"Parsing, chunking, embedding and graph-extracting {len(files)} file(s)..."):
        try:
            result = client.upload(payload, category or None, tags or None, force)
        except ApiError as exc:
            st.error(f"Upload failed: {exc.message}")
            return
    for r in result["results"]:
        if r["status"] == "indexed":
            replaced = (
                f" (replaced {len(r['replaced_document_ids'])} older version)" if r["replaced_document_ids"] else ""
            )
            st.success(
                f"{r['name']}: indexed {r['chunks']} chunks, {r['entities']} entities in "
                f"{r['duration_ms']:.0f} ms{replaced}"
            )
        else:
            st.info(f"{r['name']}: {r['message']}")
    for e in result.get("errors", []):
        st.error(f"{e['file']}: {e['message']}")


def render(client: ApiClient) -> None:
    """!
    @brief Render the Documents page: upload, document table, chunk inspection, deletion and re-indexing.
    @param client API client.
    """
    st.title("Documents")
    _upload(client)

    try:
        documents = client.list_documents()
    except ApiError as exc:
        st.error(exc.message)
        return
    st.subheader(f"Knowledge base ({len(documents)} documents)")
    if not documents:
        st.info("No documents yet. Upload files above or run `python scripts/ingest_documents.py`.")
        return
    frame = pd.DataFrame(documents)[
        [
            "name",
            "document_type",
            "status",
            "chunk_count",
            "entity_count",
            "page_count",
            "category",
            "tags",
            "size_bytes",
            "indexed_at",
            "document_id",
        ]
    ]
    st.dataframe(frame, hide_index=True, use_container_width=True)
    failed = [d for d in documents if d["status"] == "failed"]
    for d in failed:
        st.warning(f"{d['name']} failed: {d.get('error')}")

    st.subheader("Inspect / delete")
    names = {f"{d['name']} ({d['document_id'][:12]})": d["document_id"] for d in documents}
    choice = st.selectbox("Document", list(names))
    doc_id = names[choice]
    c1, c2 = st.columns(2)
    if c1.button("Show chunks"):
        try:
            detail = client.get_document(doc_id, include_chunks=True)
        except ApiError as exc:
            st.error(exc.message)
        else:
            st.caption(f"{detail['chunk_count']} chunks in SQLite, {detail['vector_count']} vectors in Qdrant")
            for chunk in detail.get("chunks") or []:
                label = f"#{chunk['chunk_index']}"
                if chunk.get("page_number"):
                    label += f" - page {chunk['page_number']}"
                if chunk.get("section"):
                    label += f" - {chunk['section']}"
                with st.expander(label):
                    st.text(chunk["text"])
    confirm = c2.checkbox("Confirm deletion")
    if c2.button("Delete document", type="secondary", disabled=not confirm):
        try:
            client.delete_document(doc_id)
            st.success("Deleted the document, its chunks, vectors and graph contributions.")
            st.rerun()
        except ApiError as exc:
            st.error(exc.message)

    st.subheader("Re-index")
    with st.form("reindex"):
        selection = st.multiselect("Documents (empty = all)", list(names))
        r1, r2 = st.columns(2)
        recreate = r1.checkbox("Recreate vector collection", help="Needed after changing the embedding model.")
        rechunk = r2.checkbox("Re-chunk from stored files", help="Apply new chunk size / overlap settings.")
        go = st.form_submit_button("Re-index")
    if go:
        with st.spinner("Re-indexing..."):
            try:
                result = client.reindex([names[s] for s in selection], recreate, rechunk)
            except ApiError as exc:
                st.error(exc.message)
                return
        st.success(f"Re-indexed {len(result['reindexed'])} document(s) in {result['duration_ms']:.0f} ms.")
        for f in result["failed"]:
            st.error(f"{f.get('document_id')}: {f.get('error')}")
