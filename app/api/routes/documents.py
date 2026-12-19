"""!
@file documents.py
@brief Document routes: upload, list, inspect, delete and reindex.
@author nitya
"""

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import DocumentDetail, DocumentInfo, ReindexRequest, ReindexResponse, UploadResponse, UploadResult
from app.core.exceptions import AppError, ValidationError

router = APIRouter(prefix="/documents", tags=["documents"])


## @brief Upload and index one or more PDF/TXT/Markdown files.
#  @details Each file is read up to max_upload_bytes + 1 so oversized files are detected without
#  reading them fully. With a single file an error is raised as is; with several files errors are
#  collected per file. Status: 201 normally, 200 if every file was a duplicate, 422 if all failed.
#  @param response Response object, used to adjust the status code.
#  @param files Uploaded files (PDF, TXT, Markdown).
#  @param category Optional category applied to every file.
#  @param tags Optional comma-separated tags applied to every file.
#  @param force Re-ingest even if identical content already exists.
#  @param container Dependency container (injected).
#  @return Per-file results and errors.
#  @throws ValidationError If no files were provided.
@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index one or more PDF/TXT/Markdown files",
)
def upload_documents(  # sync: FastAPI runs it in the threadpool so indexing does not block the event loop
    response: Response,
    files: list[UploadFile] = File(..., description="PDF, TXT or Markdown files"),
    category: str | None = Form(None, max_length=128),
    tags: str | None = Form(None, description="Comma-separated tags"),
    force: bool = Form(False, description="Re-ingest even if identical content exists"),
    container: AppContainer = Depends(get_container),
) -> UploadResponse:
    if not files:
        raise ValidationError("No files were provided.")
    tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()]
    results, errors = [], []
    for upload in files:
        content = upload.file.read(container.settings.max_upload_bytes + 1)
        try:
            result = container.document_service.upload(content, upload.filename or "upload", category, tag_list, force)
            results.append(UploadResult(**result.to_dict()))
        except AppError as exc:
            if len(files) == 1:
                raise
            errors.append({"file": upload.filename, "error": exc.error_code, "message": exc.message})
    if results and all(r.status == "duplicate" for r in results):
        response.status_code = status.HTTP_200_OK
    elif errors and not results:
        response.status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    return UploadResponse(results=results, errors=errors)


## @brief List all documents and their ingestion status.
#  @param container Dependency container (injected).
#  @return One DocumentInfo per document.
@router.get("", response_model=list[DocumentInfo], summary="List documents and their ingestion status")
def list_documents(container: AppContainer = Depends(get_container)) -> list[DocumentInfo]:
    return [DocumentInfo(**d) for d in container.document_service.list_documents()]


## @brief Metadata of one document, optionally with its chunks.
#  @param document_id Document id.
#  @param include_chunks Include the document's chunks in the response.
#  @param container Dependency container (injected).
#  @return The document details.
@router.get("/{document_id}", response_model=DocumentDetail, summary="Document metadata (optionally with chunks)")
def get_document(
    document_id: str, include_chunks: bool = Query(False), container: AppContainer = Depends(get_container)
) -> DocumentDetail:
    return DocumentDetail(**container.document_service.get_document(document_id, include_chunks))


## @brief Delete a document, its vectors and its knowledge-graph contributions.
#  @param document_id Document id.
#  @param container Dependency container (injected).
#  @return Empty 204 response.
@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document, its vectors and its knowledge-graph contributions",
)
def delete_document(document_id: str, container: AppContainer = Depends(get_container)) -> Response:
    container.document_service.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


## @brief Re-embed and optionally re-chunk documents.
#  @param request Which documents, whether to recreate the collection and whether to re-chunk.
#  @param container Dependency container (injected).
#  @return Reindexed ids, failures and duration.
@router.post("/reindex", response_model=ReindexResponse, summary="Re-embed / re-chunk documents")
def reindex(request: ReindexRequest, container: AppContainer = Depends(get_container)) -> ReindexResponse:
    result = container.document_service.reindex(request.document_ids, request.recreate_collection, request.rechunk)
    return ReindexResponse(**result)
