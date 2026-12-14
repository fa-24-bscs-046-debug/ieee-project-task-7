"""Streamlit UI:  streamlit run app.py"""

import streamlit as st

from rag import RAGAssistant, get_llm

SAMPLE = "sample_docs/course_handbook.txt"

st.set_page_config(page_title="Document Intelligence Assistant", page_icon="📄")
st.title("📄 AI-Powered Document Intelligence")
st.caption("Upload a PDF/TXT, then ask questions. Answers come only from your document.")


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def load_assistant(backend):
    return RAGAssistant(get_llm(backend))


with st.sidebar:
    backend = st.radio(
        "LLM backend", ["api", "local"],
        help="'api' needs LLM_API_KEY in .env; 'local' runs flan-t5 on CPU (weaker answers).",
    )
    k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    upload = st.file_uploader("Upload a document", type=["pdf", "txt"])
    use_sample = st.button("Use sample handbook")

try:
    assistant = load_assistant(backend)
except Exception as e:
    st.error(f"Could not start the LLM backend: {e}")
    st.stop()

# --- which document does the user want? (the most recent action wins) ---
state = st.session_state
if use_sample:
    state.active = "sample"
if upload is not None:
    upload_id = (upload.name, upload.size)
    if state.get("upload_id") != upload_id:  # a new file was just uploaded
        state.upload_id = upload_id
        state.active = "upload"

if state.get("active") == "upload" and upload is not None:
    wanted_key, source = f"upload:{upload.name}:{upload.size}", upload
elif state.get("active") == "sample":
    wanted_key, source = f"sample:{SAMPLE}", SAMPLE
else:
    wanted_key, source = None, None

# Each backend has its own assistant, so index again whenever this one holds a different document.
if source is not None and getattr(assistant, "doc_key", None) != wanted_key:
    try:
        with st.spinner("Reading, chunking and embedding..."):
            n = assistant.ingest(source)
        assistant.doc_key = wanted_key
        st.success(f"Indexed {n} chunks from {assistant.doc_name}")
    except ValueError as e:
        st.error(str(e))
        st.stop()

if assistant.collection is None:
    st.info("Upload a document or click 'Use sample handbook' to begin.")
    st.stop()

st.write(f"**Active document:** {assistant.doc_name}")
question = st.text_input("Ask a question about the document")
if question:
    with st.spinner("Thinking..."):
        try:
            result = assistant.ask(question, k)
        except Exception as e:
            st.error(f"The LLM call failed: {e}")
            st.stop()
    st.subheader("Answer")
    st.write(result["answer"])
    pages = sorted({s["page"] for s in result["sources"]})
    st.caption("Retrieved from page(s): " + ", ".join(map(str, pages)))
    with st.expander("Retrieved context (what the LLM saw)"):
        for i, s in enumerate(result["sources"], 1):
            st.markdown(f"**Chunk {i}** · page {s['page']} · similarity {s['score']}")
            st.write(s["text"])
