"""!
@file chat.py
@brief Chat routes: grounded answers (blocking and streamed) and session history.
@author nitya
"""

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import ChatHistoryResponse, ChatRequest, ChatResponse
from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.services.chat_service import ChatOptions

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger(__name__)


def _options(request: ChatRequest) -> ChatOptions:
    """!
    @brief Extract the ChatOptions part of a chat request.
    @param request The chat request.
    @return ChatOptions with every field except question and session_id.
    """
    return ChatOptions(**request.model_dump(exclude={"question", "session_id"}))


## @brief Answer a question with citations and store the turn in the session history.
#  @param request Question, session id and chat options.
#  @param container Dependency container (injected).
#  @return The full chat response.
@router.post("", response_model=ChatResponse, summary="Ask a question (grounded answer with citations)")
def chat(request: ChatRequest, container: AppContainer = Depends(get_container)) -> ChatResponse:
    result = container.chat_service.ask(request.question, request.session_id, _options(request))
    return ChatResponse(**result)


## @brief Answer a question as a stream of NDJSON events (start, token..., end).
#  @details Errors raised while streaming cannot change the HTTP status any more, so they are sent
#  as a final {"type": "error"} event instead.
#  @param request Question, session id and chat options.
#  @param container Dependency container (injected).
#  @return StreamingResponse with media type application/x-ndjson.
@router.post(
    "/stream",
    summary="Ask a question with a streamed answer (NDJSON events)",
    response_description="application/x-ndjson stream of start / token / end events",
)
def chat_stream(request: ChatRequest, container: AppContainer = Depends(get_container)) -> StreamingResponse:
    def events() -> Iterator[str]:
        """!
        @brief Serialise the chat service's events as NDJSON lines.
        @return Iterator of JSON lines, ending with an error event if generation fails.
        """
        try:
            for event in container.chat_service.stream(request.question, request.session_id, _options(request)):
                yield json.dumps(event, default=str) + "\n"
        except AppError as exc:
            yield json.dumps({"type": "error", "error": exc.error_code, "message": exc.message}) + "\n"
        except Exception:
            logger.exception("Streaming chat failed")
            yield (
                json.dumps(
                    {
                        "type": "error",
                        "error": "internal_error",
                        "message": "An unexpected error occurred while generating the answer.",
                    }
                )
                + "\n"
            )

    return StreamingResponse(events(), media_type="application/x-ndjson")


## @brief Stored conversation history of a session.
#  @param session_id Session id.
#  @param container Dependency container (injected).
#  @return Session id and its messages.
@router.get("/history", response_model=ChatHistoryResponse, summary="Conversation history for a session")
def chat_history(
    session_id: str = Query("default", max_length=64), container: AppContainer = Depends(get_container)
) -> ChatHistoryResponse:
    return ChatHistoryResponse(session_id=session_id, messages=container.chat_service.history(session_id))


## @brief Delete a session's conversation history.
#  @param session_id Session id.
#  @param container Dependency container (injected).
#  @return Session id and number of deleted messages.
@router.delete("/history", summary="Clear a session's conversation history")
def clear_history(
    session_id: str = Query("default", max_length=64), container: AppContainer = Depends(get_container)
) -> dict:
    return {"session_id": session_id, "deleted": container.chat_service.clear(session_id)}
