import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Advanced RAG", layout="wide")
st.title("Advanced RAG -- Ask Your Documents")

# ---- Sidebar: Settings & Document Management ----
with st.sidebar:
    st.header("Settings")
    rag_mode = st.toggle("Advanced RAG", value=True)
    mode_label = "advanced" if rag_mode else "naive"
    st.caption(
        "**Advanced**: semantic chunking, hybrid search, query expansion, reranking"
        if rag_mode
        else "**Naive**: fixed-size chunks, vector-only search"
    )

    chunking_mode = "semantic" if rag_mode else "naive"

    st.divider()
    st.header("Documents")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt", "docx"],
    )
    if uploaded_file and st.button("Process Upload"):
        with st.spinner("Uploading and processing..."):
            resp = requests.post(
                f"{API_URL}/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                    )
                },
                data={"chunking": chunking_mode},
            )
            if resp.ok:
                data = resp.json()
                st.success(data["message"])
            else:
                st.error(f"Upload failed: {resp.text}")

    st.divider()
    st.subheader("Uploaded Documents")

    try:
        docs_resp = requests.get(f"{API_URL}/documents")
        if docs_resp.ok:
            docs = docs_resp.json()
            if not docs:
                st.info("No documents uploaded yet.")
            for doc in docs:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f"{doc['filename']} ({doc['num_chunks']} chunks)")
                with col2:
                    if st.button("Delete", key=doc["doc_id"]):
                        del_resp = requests.delete(
                            f"{API_URL}/documents/{doc['doc_id']}"
                        )
                        if del_resp.ok:
                            st.rerun()
                        else:
                            st.error("Delete failed")
    except requests.ConnectionError:
        st.warning("Cannot connect to backend. Is the API running on port 8000?")

# ---- Main: Chat Interface ----
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show pipeline info if available
        if "pipeline" in msg and msg["pipeline"]:
            pipe = msg["pipeline"]
            with st.expander("Pipeline Details"):
                st.markdown(f"**Mode:** {pipe.get('mode', 'unknown')}")
                if pipe.get("expanded_queries"):
                    st.markdown("**Expanded Queries:**")
                    for i, q in enumerate(pipe["expanded_queries"]):
                        st.markdown(f"  {i+1}. {q}")
                if pipe.get("candidates_before_rerank") is not None:
                    st.markdown(
                        f"**Retrieved:** {pipe['candidates_before_rerank']} candidates "
                        f"-> **Reranked to:** {pipe.get('candidates_after_rerank', '?')}"
                    )

        if "sources" in msg and msg["sources"]:
            with st.expander(f"Sources ({len(msg['sources'])} chunks)"):
                for src in msg["sources"]:
                    score_str = ""
                    if src.get("rerank_score") is not None:
                        score_str = f" | relevance: {src['rerank_score']:.3f}"
                    st.markdown(
                        f"**{src['document_name']}** (chunk {src['chunk_index']}{score_str})"
                    )
                    st.text(
                        src["text"][:300]
                        + ("..." if len(src["text"]) > 300 else "")
                    )
                    st.divider()

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        spinner_text = "Running advanced pipeline..." if rag_mode else "Thinking..."
        with st.spinner(spinner_text):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json={"question": question, "mode": mode_label},
                    timeout=180,
                )
                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    pipeline = data.get("pipeline")

                    st.markdown(answer)

                    # Show pipeline details
                    if pipeline:
                        with st.expander("Pipeline Details"):
                            st.markdown(f"**Mode:** {pipeline.get('mode', 'unknown')}")
                            if pipeline.get("expanded_queries"):
                                st.markdown("**Expanded Queries:**")
                                for i, q in enumerate(pipeline["expanded_queries"]):
                                    st.markdown(f"  {i+1}. {q}")
                            if pipeline.get("candidates_before_rerank") is not None:
                                st.markdown(
                                    f"**Retrieved:** {pipeline['candidates_before_rerank']} candidates "
                                    f"-> **Reranked to:** {pipeline.get('candidates_after_rerank', '?')}"
                                )

                    if sources:
                        with st.expander(f"Sources ({len(sources)} chunks)"):
                            for src in sources:
                                score_str = ""
                                if src.get("rerank_score") is not None:
                                    score_str = f" | relevance: {src['rerank_score']:.3f}"
                                st.markdown(
                                    f"**{src['document_name']}** (chunk {src['chunk_index']}{score_str})"
                                )
                                st.text(
                                    src["text"][:300]
                                    + ("..." if len(src["text"]) > 300 else "")
                                )
                                st.divider()

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "pipeline": pipeline,
                        }
                    )
                else:
                    error_msg = f"Error: {resp.text}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )
            except requests.ConnectionError:
                st.error("Cannot connect to backend API. Is it running?")
            except requests.Timeout:
                st.error("Request timed out. The LLM may be taking too long.")
