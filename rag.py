import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


st.set_page_config(page_title="Student RAG Assistant", page_icon="📚", layout="centered")
st.title("📚 Student RAG Assistant")


@st.cache_resource
def load_embedding_model():
   return HuggingFaceEmbeddings(
       model_name="sentence-transformers/all-MiniLM-L6-v2"
   )


@st.cache_resource
def load_vector_db(_embedding):
   return Chroma(
       persist_directory="vector_db",
       embedding_function=_embedding,
       collection_name="college_docs",
   )


@st.cache_resource
def load_llm():
   return OllamaLLM(model="phi", temperature=0)


try:
   embedding = load_embedding_model()
   vector_db = load_vector_db(embedding)
   llm = load_llm()
   doc_count = vector_db._collection.count()
   if doc_count == 0:
       st.error("Vector store is empty. Run `python ingest.py` first to index the PDFs.")
       st.stop()
   st.sidebar.success(f"**{doc_count}** chunks indexed")
except Exception as e:
   st.error(f"Failed to initialize resources: {e}")
   st.info("Make sure the `vector_db/` directory exists (run `python ingest.py`) and Ollama is running with the **phi** model.")
   st.stop()


with st.sidebar:
   st.header("Settings")
   num_results = st.slider("Number of sources to retrieve", min_value=1, max_value=10, value=5)
   st.divider()
   if st.button("Clear chat history"):
       st.session_state.messages = []
       st.rerun()


if "messages" not in st.session_state:
   st.session_state.messages = []


for msg in st.session_state.messages:
   with st.chat_message(msg["role"]):
       st.markdown(msg["content"])
       if "sources" in msg:
           with st.expander("📄 Sources"):
               for src in msg["sources"]:
                   st.markdown(f"- **{src.get('source', 'Unknown')}**" +
                               (f" (page {src['page']})" if "page" in src else ""))


query = st.chat_input("Ask a question about your documents...")


if query:
   st.session_state.messages.append({"role": "user", "content": query})
   with st.chat_message("user"):
       st.markdown(query)

   with st.chat_message("assistant"):
       with st.spinner("Searching documents and generating answer..."):
           results = vector_db.similarity_search_with_relevance_scores(query, k=num_results)

           if not results or results[0][1] < 0.2:
               response = "No relevant documents were found for your question."
               sources = []
               docs = []
           else:
               docs = [doc for doc, _score in results]
               context = "\n\n---\n\n".join(
                   f"[Source: {doc.metadata.get('source', 'Unknown')}, Page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
                   for doc in docs
               )

               # Build conversation history from last 3 exchanges (6 messages)
               history = st.session_state.messages[-7:-1]  # exclude current question
               history_text = ""
               if history:
                   history_text = "Previous conversation:\n"
                   for msg in history:
                       role = "Student" if msg["role"] == "user" else "Assistant"
                       history_text += f"{role}: {msg['content']}\n"
                   history_text += "\n"

               prompt = (
                   "You are a helpful college assistant. "
                   "Answer the question using ONLY the provided context. "
                   "If the answer is not in the context, say you don't know.\n\n"
                   f"Context:\n{context}\n\n"
                   f"{history_text}"
                   f"Current question: {query}\n\n"
                   "Answer:"
               )

               try:
                   response = llm.invoke(prompt)
               except Exception as e:
                   response = f"LLM error: {e}. Is Ollama running?"
               sources = [doc.metadata for doc in docs]

       st.markdown(response)
       if sources:
           with st.expander("📄 Sources"):
               for i, (doc, score) in enumerate(results):
                   src = doc.metadata
                   st.markdown(
                       f"**{i+1}.** {src.get('source', 'Unknown')}"
                       + (f" — page {src['page']}" if "page" in src else "")
                       + f" (relevance: {score:.2f})"
                   )
                   st.caption(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))

   st.session_state.messages.append({
       "role": "assistant",
       "content": response,
       "sources": sources if docs else [],
   })