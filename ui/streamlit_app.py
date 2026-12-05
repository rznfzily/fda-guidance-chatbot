"""Streamlit front end for the FDA Guidance Chatbot API.

Run the API first (start_server.ps1), then:
    streamlit run ui/streamlit_app.py
Set FDA_API_URL to point at a different API address.
"""

import json
import os
import re

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("FDA_API_URL", "http://localhost:8000")
HISTORY_TURNS = 10  # previous messages sent to the API for follow-up rewriting
SNIPPET_CHARS = 500

st.set_page_config(page_title="FDA Guidance Navigator", page_icon=":material/medical_information:", layout="wide")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)


@st.cache_data(ttl=10, show_spinner=False)
def api_is_healthy(api_url: str) -> bool:
    try:
        return requests.get(f"{api_url}/api/health", timeout=3).ok
    except requests.RequestException:
        return False


def plain(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace, truncate and escape characters that Streamlit markdown would interpret."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > limit:
        text = text[:limit].rstrip() + "..."
    return text.replace("$", r"\$")


def stream_chat(api_url: str, question: str, history: list, meta: dict):
    """Yield answer tokens from /api/chat; other SSE events are stored in `meta`."""
    try:
        with requests.post(
            f"{api_url}/api/chat",
            json={"question": question, "history": history},
            stream=True,
            timeout=(10, 180),
        ) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                kind = event.get("type")
                if kind == "token":
                    yield event["content"]
                elif kind == "filters":
                    meta["filters"] = event["description"]
                    if "filter_slot" in meta:
                        meta["filter_slot"].caption(f":material/filter_alt: Filters applied: {event['description']}")
                elif kind == "sources":
                    meta["sources"] = event["sources"]
                elif kind == "confidence":
                    meta["confidence"] = event["score"]
                elif kind == "error":
                    meta["error"] = event["message"]
                elif kind == "done":
                    break
    except requests.RequestException as exc:
        meta["error"] = f"Could not reach the API at {api_url} ({type(exc).__name__}). Is the server running?"


def with_spinner(tokens, message: str):
    """Show a spinner until the first token arrives (planning, search and reranking happen before it)."""
    spinner = st.spinner(message)
    spinner.__enter__()  # entered now, before st.write_stream starts, so it renders in the right place

    def generate():
        active = True
        try:
            for token in tokens:
                if active:
                    spinner.__exit__(None, None, None)
                    active = False
                yield token
        finally:
            if active:
                spinner.__exit__(None, None, None)

    return generate()


def fetch_followups(api_url: str, question: str, answer: str, sources: list) -> list:
    try:
        resp = requests.post(
            f"{api_url}/api/followup",
            json={"question": question, "answer": answer, "sources": sources},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json().get("questions", [])
    except (requests.RequestException, ValueError):
        return []


def render_details(msg: dict) -> None:
    """Confidence bar and numbered sources under an assistant answer."""
    sources = msg.get("sources") or []
    if not sources:
        return

    confidence = msg.get("confidence")
    if confidence is not None:
        score = max(0, min(100, round(confidence)))
        st.progress(score, text=f"Retrieval confidence: {score}/100")

    with st.expander(f"Sources ({len(sources)})", icon=":material/description:"):
        for i, src in enumerate(sources, start=1):
            meta = src.get("metadata") or {}
            title = (meta.get("title") or "Untitled").replace("[", "(").replace("]", ")")
            url = src.get("source", "")
            heading = f"**[{i}]** [{title}]({url})" if url.startswith("http") else f"**[{i}]** {title}"
            details = [
                meta.get(k)
                for k in ("fda_organization", "issue_date", "guidance_status")
                if meta.get(k)
            ]
            st.markdown(heading)
            if details:
                st.caption(" | ".join(str(d) for d in details))
            st.markdown(f"> {plain(src.get('content', ''))}")


def user_bubble(text: str) -> None:
    """User messages sit on the right; assistant messages keep the default left position."""
    with st.container(horizontal_alignment="right"):
        with st.chat_message("user", width="content"):
            st.markdown(text)


def api_history() -> list:
    return [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-HISTORY_TURNS:]
        if m["content"]
    ]


# ---------- Sidebar ----------
with st.sidebar:
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")
    if api_is_healthy(api_url):
        st.success("API is healthy", icon=":material/check_circle:")
    else:
        st.error("API not reachable", icon=":material/error:")
    if st.button("New chat", icon=":material/refresh:", width="stretch"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()
    st.caption(
        "**Source:** [FDA's public guidance documents]"
        "(https://www.fda.gov/regulatory-information/search-fda-guidance-documents) (PDFs and web pages)."
    )

st.html(
    "<h1 style='text-align:center; margin-bottom:0'>FDA Guidance Navigator</h1>"
    "<p style='text-align:center; opacity:0.65; margin-top:0.25rem'>Cited answers from FDA guidance documents</p>"
)

# ---------- History ----------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        user_bubble(msg["content"])
        continue
    with st.chat_message("assistant"):
        if msg.get("filters"):
            st.caption(f":material/filter_alt: Filters applied: {msg['filters']}")
        st.markdown(msg["content"])
        if msg.get("error"):
            st.error(msg["error"])
        render_details(msg)

# ---------- Follow-up questions (after the last answer) ----------
if st.session_state.messages and st.session_state.messages[-1].get("followups"):
    followups = st.session_state.messages[-1]["followups"][:3]
    for col, question in zip(st.columns(len(followups)), followups):
        if col.button(question, key=f"followup_{len(st.session_state.messages)}_{question}", width="stretch"):
            st.session_state.pending_prompt = question
            st.rerun()

# ---------- New question ----------
typed = st.chat_input("Ask about FDA guidance documents")
prompt = st.session_state.pending_prompt or typed
st.session_state.pending_prompt = None

if prompt:
    history = api_history()
    st.session_state.messages.append({"role": "user", "content": prompt})
    user_bubble(prompt)

    with st.chat_message("assistant"):
        meta: dict = {"filter_slot": st.empty()}
        tokens = stream_chat(api_url, prompt, history, meta)
        answer = st.write_stream(with_spinner(tokens, "Searching FDA guidance documents..."))
        if meta.get("error"):
            st.error(meta["error"])

        reply = {
            "role": "assistant",
            "content": answer or "",
            "filters": meta.get("filters"),
            "sources": meta.get("sources") or [],
            "confidence": meta.get("confidence"),
            "error": meta.get("error"),
        }
        render_details(reply)

        if reply["sources"] and not reply["error"]:
            with st.spinner("Thinking of follow-up questions..."):
                reply["followups"] = fetch_followups(api_url, prompt, reply["content"], reply["sources"])

    st.session_state.messages.append(reply)
    if reply.get("followups"):
        st.rerun()
