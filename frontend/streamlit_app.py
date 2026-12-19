"""!
@file streamlit_app.py
@brief Streamlit UI for Fathom: sidebar navigation, backend health and page dispatch.
@details
Run: ``streamlit run frontend/streamlit_app.py`` (backend must be running; set API_BASE_URL if not
localhost:8000).
@author nitya
"""

from __future__ import annotations

import streamlit as st
from api_client import DEFAULT_API_URL, ApiClient, ApiError
from views import analytics, chat, documents, evaluation, retrieval

st.set_page_config(page_title="Fathom", page_icon=":material/hub:", layout="wide")

## Sidebar page name -> render function of that page.
PAGES = {
    "Chat": chat.render,
    "Documents": documents.render,
    "Retrieval inspector": retrieval.render,
    "Analytics": analytics.render,
    "Evaluation": evaluation.render,
}


def _client() -> ApiClient:
    """!
    @brief Return the API client for the current session, rebuilding it when the base URL changes.
    @return The cached ApiClient for the URL in the "Connection" box.
    """
    url = st.session_state.get("api_url", DEFAULT_API_URL)
    if st.session_state.get("_client_url") != url:
        st.session_state["_client"] = ApiClient(url)
        st.session_state["_client_url"] = url
    return st.session_state["_client"]


def _sidebar_health(client: ApiClient) -> None:
    """!
    @brief Show backend status and component details (counts, models, graph size) in the sidebar.
    @param client API client used to call /health.
    """
    try:
        health = client.health()
    except ApiError as exc:
        st.sidebar.error(exc.message)
        return
    comps = health["components"]
    db = comps["database"]
    status = "Backend online" if health["status"] == "ok" else "Backend degraded"
    st.sidebar.success(f"{status} - v{health['version']}")
    llm = comps["llm"]
    st.sidebar.caption(
        f"Documents: {db['documents']} - chunks: {db['chunks']} - vectors: {comps['vector_store'].get('points', '?')}\n\n"
        f"Embeddings: `{comps['embedding_model']}`\n\n"
        f"Reranker: {'available' if comps['reranker']['available'] else 'not available'}\n\n"
        f"LLM: {llm['provider']}{' / ' + llm['model'] if llm['model'] else ''} ({llm['mode']} mode)\n\n"
        f"Graph: {comps['knowledge_graph']['nodes']} entities, {comps['knowledge_graph']['edges']} relations"
    )


def main() -> None:
    """!
    @brief Build the sidebar (navigation, connection settings, health) and render the selected page.
    """
    st.sidebar.title("Fathom")
    page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
    with st.sidebar.expander("Connection"):
        st.text_input("API base URL", value=DEFAULT_API_URL, key="api_url")
    client = _client()
    _sidebar_health(client)
    PAGES[page](client)


# Streamlit executes this file top to bottom on every rerun, so main() is called at module level.
main()
