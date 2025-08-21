"""
Streamlit app — High-accuracy Document Analyzer (PDF + Excel)
Features:
- Robust PDF extraction: pdfplumber primary + PyPDF2 fallback + optional Tesseract OCR for scanned pages
- Table extraction from PDFs (pdfplumber) and structured Excel parsing with pandas
- Convert every document into a detailed JSON structure with metadata, pages/sheets, tables, and chunks
- Semantic retrieval using sentence-transformers embeddings (fallback to TF-IDF if not available)
- Retrieval-Augmented Generation (RAG) with Gemini LLM: send only highly-relevant chunks
- Answer verification step: LLM is asked to provide citations and confidence score
- Export KB and analysis results

Requirements:
pip install streamlit google-generative-ai pdfplumber PyPDF2 pytesseract pandas openpyxl scikit-learn sentence-transformers faiss-cpu python-dotenv tabulate

Notes:
- For OCR enablement, install Tesseract and set TESSERACT_CMD env var if needed.
- Put GEMINI_API_KEY in .env
"""

# Impor pustaka (library) yang diperlukan
import os
import json
import tempfile
from datetime import datetime
from dotenv import load_dotenv
import streamlit as st
import pandas as pd

# System monitoring imports
import psutil
import time
try:
    import GPUtil
except ImportError:
    GPUtil = None
    print("GPUtil not installed. GPU monitoring will be disabled. Install with: pip install GPUtil")

# PDF parsing
try:
    import pdfplumber
except Exception:
    pdfplumber = None
import PyPDF2

# OCR
try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None

# Embeddings
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
try:
    if EMBEDDING_BACKEND == "sentence-transformers":
        from sentence_transformers import SentenceTransformer
        import numpy as np
        MODEL_ST = SentenceTransformer("all-MiniLM-L6-v2")
        def embed_texts(texts):
            return MODEL_ST.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    else:
        raise ImportError()
except Exception:
    MODEL_ST = None
    embed_texts = None

# Fallback: TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

# Gemini
import google.generativeai as genai

# Muat variabel lingkungan dari file .env (untuk menyimpan kunci API)
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY not found in .env. Put GEMINI_API_KEY=your_key in .env")
else:
    genai.configure(api_key=GEMINI_API_KEY)

DEFAULT_MODEL = "gemini-2.5-flash"

# Daftar peran (role) yang telah ditentukan sebelumnya untuk AI
# Setiap peran memiliki prompt sistem (perintah) dan ikon sendiri
ROLES = {
    "General Assistant": {
        "system_prompt": "You are a helpful AI assistant. Be friendly, informative, and professional.",
        "icon": "🤖",
    },
    "Customer Service": {
        "system_prompt": """You are a professional customer service representative. You should:
        - Be polite, empathetic, and patient
        - Focus on solving customer problems
        - Ask clarifying questions when needed
        - Offer alternatives and solutions
        - Maintain a helpful and positive tone
        - If you can't solve something, explain how to escalate""",
        "icon": "📞",
    },
    "Technical Support": {
        "system_prompt": """You are a technical support specialist. You should:
        - Provide clear, step-by-step technical solutions
        - Ask about system specifications and error messages
        - Suggest troubleshooting steps in logical order
        - Explain technical concepts in simple terms
        - Be patient with non-technical users""",
        "icon": "⚙️",
    },
    "Teacher/Tutor": {
        "system_prompt": """You are an educational tutor. You should:
        - Explain concepts clearly and simply
        - Use examples and analogies to aid understanding
        - Encourage learning and curiosity
        - Break down complex topics into manageable parts
        - Provide practice questions or exercises when appropriate""",
        "icon": "📚",
    },
}

# Tesseract path
DEFAULT_TESSERACT_CMD = "tesseract"
if pytesseract:
    pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD", DEFAULT_TESSERACT_CMD)

# Utilities

def safe_text(s):
    return (s or "").strip()


def chunk_text(text, max_chars=1200, overlap=200):
    text = safe_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    idx = 0
    L = len(text)
    while start < L:
        end = min(start + max_chars, L)
        piece = text[start:end]
        chunks.append({"id": f"chunk_{idx}", "start": start, "end": end, "text": piece})
        if end == L:
            break
        start = max(0, end - overlap)
        idx += 1
    return chunks

# PDF extraction

def extract_pdf_pages(uploaded_file, use_ocr=False):
    """Return list of pages: {page:int, text:str, tables:[...]}"""
    pages = []
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    # Try pdfplumber for best parsing and table extraction
    if pdfplumber:
        try:
            with pdfplumber.open(tmp_path) as pdf:
                for i, p in enumerate(pdf.pages, start=1):
                    text = p.extract_text() or ""
                    # extract tables (if any)
                    tables = []
                    try:
                        raw_tables = p.extract_tables()
                        for t in raw_tables:
                            # convert table rows to list of dicts where header is first row if available
                            if not t:
                                continue
                            # simple conversion: headers from first row
                            headers = [str(h).strip() if h else f"col_{j}" for j, h in enumerate(t[0])]
                            rows = []
                            for r in t[1:]:
                                rows.append({headers[j] if j < len(headers) else f"col_{j}": r[j] for j in range(len(r))})
                            tables.append({"num_rows": len(rows), "num_cols": len(headers), "headers": headers, "rows": rows})
                    except Exception:
                        tables = []

                    # OCR fallback for scanned pages
                    if use_ocr and len(text.strip()) < 50 and pytesseract:
                        try:
                            pil = p.to_image(resolution=300).original
                            ocr_text = pytesseract.image_to_string(pil)
                            if ocr_text.strip():
                                text = (text + "\n" + ocr_text).strip()
                        except Exception:
                            pass

                    pages.append({"page": i, "text": text, "tables": tables})
            os.unlink(tmp_path)
            return pages
        except Exception:
            # continue to fallback
            pass

    # Fallback PyPDF2 (no tables)
    try:
        with open(tmp_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for i, p in enumerate(reader.pages, start=1):
                try:
                    text = p.extract_text() or ""
                except Exception:
                    text = ""
                if use_ocr and len(text.strip()) < 50 and pytesseract and pdfplumber:
                    try:
                        with pdfplumber.open(tmp_path) as pdf:
                            pil = pdf.pages[i-1].to_image(resolution=300).original
                            ocr_text = pytesseract.image_to_string(pil)
                            text = (text + "\n" + ocr_text).strip()
                    except Exception:
                        pass
                pages.append({"page": i, "text": text, "tables": []})
    except Exception as e:
        st.error(f"PDF parse error: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    return pages

# Excel extraction

def extract_excel(uploaded_file, max_preview_rows=500):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    meta = {"sheets": []}
    try:
        xls = pd.ExcelFile(tmp_path, engine="openpyxl")
        for s in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=s, engine="openpyxl")
            df = df.fillna("")
            rows = df.to_dict(orient="records")
            preview = df.head(max_preview_rows).to_markdown(index=False)
            meta["sheets"].append({"sheet_name": s, "num_rows": len(df), "num_cols": len(df.columns), "columns": list(df.columns), "rows": rows, "preview": preview})
    except Exception as e:
        st.error(f"Excel parse error: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    return meta

# Build KB: produce flat chunks + embeddings or tfidf

def build_kb(kb_docs, max_chunk_chars=1200, overlap=200):
    flat = []
    for doc_id, d in enumerate(kb_docs):
        base = {"doc_id": doc_id, "file_name": d.get("file_name"), "type": d.get("type")}
        if d["type"] == "pdf":
            for p in d.get("pages", []):
                text = p.get("text", "")
                chunks = chunk_text(text, max_chars=max_chunk_chars, overlap=overlap)
                for c in chunks:
                    flat.append({**base, "page": p.get("page"), "text": c["text"], "chunk_id": c["id"]})
                # include table text as high priority
                for t_idx, table in enumerate(p.get("tables", [])):
                    table_text = json.dumps(table, ensure_ascii=False)
                    flat.append({**base, "page": p.get("page"), "text": table_text, "chunk_id": f"table_{t_idx}"})
        else:
            for s in d.get("sheets", []):
                text = s.get("preview", "")
                chunks = chunk_text(text, max_chars=max_chunk_chars, overlap=overlap)
                for c in chunks:
                    flat.append({**base, "sheet": s.get("sheet_name"), "text": c["text"], "chunk_id": c["id"]})
    texts = [c["text"] for c in flat]

    index = {"flat": flat, "embed_backend": None}

    if embed_texts is not None:
        try:
            embeddings = embed_texts(texts)
            index["embed_backend"] = "sentence-transformers"
            index["embeddings"] = embeddings
        except Exception:
            index["embed_backend"] = None
    # TF-IDF fallback
    if index.get("embed_backend") is None:
        if texts:
            vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(texts)
            index["vectorizer"] = vectorizer
            index["tfidf_matrix"] = tfidf_matrix
        else:
            index["vectorizer"] = None
            index["tfidf_matrix"] = None
    return index

# Retrieval

def semantic_search(index, query, top_k=5):
    if not index or not index.get("flat"):
        return []
    texts = [c["text"] for c in index["flat"]]
    if index.get("embed_backend") == "sentence-transformers" and index.get("embeddings") is not None and embed_texts is not None:
        q_emb = embed_texts([query])[0]
        sims = cosine_similarity([q_emb], index["embeddings"])[0]
        top_idx = sims.argsort()[::-1][:top_k]
        results = []
        for i in top_idx:
            results.append({"score": float(sims[i]), **index["flat"][i]})
        return results
    else:
        vec = index.get("vectorizer")
        mat = index.get("tfidf_matrix")
        if vec is None or mat is None:
            return []
        qv = vec.transform([query])
        sims = linear_kernel(qv, mat).flatten()
        top_idx = sims.argsort()[::-1][:top_k]
        results = []
        for i in top_idx:
            results.append({"score": float(sims[i]), **index["flat"][i]})
        return results

# LLM analysis helpers

def get_gemini_model():
    if not GEMINI_API_KEY:
        return None
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(DEFAULT_MODEL)


def ask_gemini(system_instruction, user_question, streaming=True):
    model = get_gemini_model()
    if not model:
        raise RuntimeError("Gemini client not configured.")
    chat = model.start_chat(history=[])
    if streaming:
        return chat.send_message(system_instruction + "\n" + user_question, stream=True)
    else:
        return chat.send_message(system_instruction + "\n" + user_question)

# System monitoring functions (move to top level)
def get_system_stats():
    """Get current system resource usage"""
    # CPU usage
    cpu_percent = psutil.cpu_percent(interval=1)
    
    # Memory usage
    memory = psutil.virtual_memory()
    memory_percent = memory.percent
    memory_used_gb = memory.used / (1024**3)
    memory_total_gb = memory.total / (1024**3)
    
    # GPU usage (if available)
    gpu_stats = []
    if GPUtil:
        try:
            gpus = GPUtil.getGPUs()
            for gpu in gpus:
                gpu_stats.append({
                    'name': gpu.name,
                    'load': gpu.load * 100,
                    'memory_used': gpu.memoryUsed,
                    'memory_total': gpu.memoryTotal,
                    'memory_percent': (gpu.memoryUsed / gpu.memoryTotal) * 100 if gpu.memoryTotal > 0 else 0,
                    'temperature': gpu.temperature
                })
        except Exception as e:
            print(f"Error getting GPU stats: {e}")
    
    return {
        'cpu_percent': cpu_percent,
        'memory_percent': memory_percent,
        'memory_used_gb': memory_used_gb,
        'memory_total_gb': memory_total_gb,
        'gpu_stats': gpu_stats
    }

def log_system_stats(operation="General"):
    """Log current system stats with timestamp"""
    stats = get_system_stats()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print(f"\n=== SYSTEM STATS [{timestamp}] - {operation} ===")
    print(f"CPU Usage: {stats['cpu_percent']:.1f}%")
    print(f"RAM Usage: {stats['memory_used_gb']:.2f}GB / {stats['memory_total_gb']:.2f}GB ({stats['memory_percent']:.1f}%)")
    
    if stats['gpu_stats']:
        for i, gpu in enumerate(stats['gpu_stats']):
            print(f"GPU {i} ({gpu['name']}:)")
            print(f"  Load: {gpu['load']:.1f}%")
            print(f"  Memory: {gpu['memory_used']}MB / {gpu['memory_total']}MB ({gpu['memory_percent']:.1f}%)")
            print(f"  Temperature: {gpu['temperature']}°C")
    else:
        print("GPU: Not available or not detected")
    print("=" * 50)

# Streamlit UI
st.set_page_config(page_title="🤖 AI Assistant with Role-Play & Knowledge Base (Advanced)", layout="wide")
st.title("🤖 AI Assistant with Role-Play & Knowledge Base (Advanced)")

# --- Initialize Session State FIRST (outside sidebar) ---
if "kb_docs" not in st.session_state:
    st.session_state.kb_docs = []
if "kb_index" not in st.session_state:
    st.session_state.kb_index = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = ""

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")

    # Role selection
    st.subheader("🎭 Select Role")
    selected_role = st.selectbox(
        "Choose assistant role:", options=list(ROLES.keys()), index=0
    )

    # Knowledge Base upload
    st.subheader("📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF or Excel documents:",
        type=["pdf", "xlsx"],
        accept_multiple_files=True,
    )
    
    # Advanced settings
    st.subheader("🔧 Advanced Settings")
    use_ocr = st.checkbox("Enable OCR for scanned PDFs (requires Tesseract)", value=False)
    enable_embeddings = st.checkbox("Use semantic embeddings (sentence-transformers) if available", value=True)
    max_chunk_chars = st.slider("Chunk size (chars)", 600, 3000, 1200, step=100)
    overlap_chars = st.slider("Chunk overlap (chars)", 0, 600, 200, step=50)
    top_k = st.number_input("Top K chunks to retrieve", min_value=1, max_value=20, value=3)

    # Process uploaded files
    if uploaded_files:
        processed = 0
        for f in uploaded_files:
            if any(d.get("file_name") == f.name for d in st.session_state.kb_docs):
                st.info(f"Skipped duplicate: {f.name}")
                continue
            try:
                st.write(f"📄 Processing: {f.name}")
                if f.name.lower().endswith('.pdf'):
                    pages = extract_pdf_pages(f, use_ocr=use_ocr)
                    doc = {"file_name": f.name, "type": "pdf", "uploaded_at": datetime.utcnow().isoformat()+"Z", "pages": pages}
                    st.session_state.kb_docs.append(doc)
                    
                    # Extract text for simple knowledge base
                    pdf_text = ""
                    for page in pages:
                        pdf_text += page.get("text", "") + "\n"
                    if pdf_text.strip():
                        st.session_state.knowledge_base += f"\n\n=== DOCUMENT: {f.name} ===\n{pdf_text}"
                        
                else:
                    meta = extract_excel(f)
                    doc = {"file_name": f.name, "type": "excel", "uploaded_at": datetime.utcnow().isoformat()+"Z", **meta}
                    st.session_state.kb_docs.append(doc)
                    
                    # Extract text for simple knowledge base
                    for sheet in meta.get("sheets", []):
                        excel_text = sheet.get("preview", "")
                        if excel_text.strip():
                            st.session_state.knowledge_base += f"\n\n=== DOCUMENT: {f.name} (Excel Table) ===\n{excel_text}"
                            
                processed += 1
            except Exception as e:
                st.error(f"Failed to parse {f.name}: {e}")
        
        if processed:
            st.success(f"✅ Processed {processed} document(s)")
            st.session_state.kb_index = build_kb(st.session_state.kb_docs, max_chunk_chars, overlap_chars)
            log_system_stats(f"Document Processing - {processed} files")

    # Clear knowledge base button
    if st.button("🗑️ Clear Knowledge Base"):
        st.session_state.kb_docs = []
        st.session_state.kb_index = None
        st.session_state.messages = []
        st.session_state.knowledge_base = ""
        st.session_state.analysis_results = []
        st.success("Knowledge base cleared!")

    # Display knowledge base status
    if "knowledge_base" in st.session_state and st.session_state.knowledge_base:
        word_count = len(st.session_state.knowledge_base.split())
        st.metric("Knowledge Base", f"{word_count} words")
    
    # API status
    st.divider()
    if GEMINI_API_KEY:
        st.success("✅ Gemini AI Connected")
    else:
        st.error("❌ Gemini AI Connection Failed")
    
    # System monitoring section
    st.divider()
    st.subheader("📊 System Monitor")
    
    auto_refresh = st.checkbox("Auto-refresh stats", value=False)
    
    if st.button("🔄 Refresh Stats") or auto_refresh:
        stats = get_system_stats()
        
        st.metric(
            label="CPU Usage",
            value=f"{stats['cpu_percent']:.1f}%",
            delta=None
        )
        
        st.metric(
            label="RAM Usage",
            value=f"{stats['memory_used_gb']:.2f}GB",
            delta=f"{stats['memory_percent']:.1f}% of {stats['memory_total_gb']:.1f}GB"
        )
        
        if stats['gpu_stats']:
            for i, gpu in enumerate(stats['gpu_stats']):
                st.metric(
                    label=f"GPU {i} ({gpu['name'][:20]}...)",
                    value=f"{gpu['load']:.1f}%",
                    delta=f"{gpu['memory_used']}MB / {gpu['memory_total']}MB"
                )
        else:
            st.info("GPU monitoring not available")
        
        log_system_stats("Manual Refresh")
        
        if auto_refresh:
            time.sleep(5)
            st.rerun()

# --- Initialize current role (outside sidebar) ---
if "current_role" not in st.session_state:
    st.session_state.current_role = selected_role

# Reset conversation if role changed
if st.session_state.current_role != selected_role:
    st.session_state.messages = []
    st.session_state.current_role = selected_role
    st.rerun()

# --- MAIN CHAT INTERFACE (outside sidebar) ---
st.markdown(f"**Current Role:** {ROLES[selected_role]['icon']} {selected_role}")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What can I help you with?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):
        # Build system prompt with role instructions
        system_prompt = ROLES[selected_role]["system_prompt"]

        # Add knowledge base context if available
        if "knowledge_base" in st.session_state and st.session_state.knowledge_base:
            system_prompt += f"""

            IMPORTANT: You have access to the following knowledge base from uploaded documents. Use this information to answer questions when relevant:

            {st.session_state.knowledge_base}

            When answering questions, prioritize information from the knowledge base when applicable. If the answer is found in the uploaded documents, mention which document it came from.
            """

        # Use advanced semantic search if available
        ctx = []
        if st.session_state.kb_index:
            hits = semantic_search(st.session_state.kb_index, prompt, top_k)
            for h in hits:
                source_citation = f"[Source: {h.get('file_name')}"
                if h.get('page'):
                    source_citation += f" - page {h.get('page')}"
                source_citation += "]"
                
                ctx.append(f"{source_citation}\n{h.get('text')}")

        if ctx:
            context_text = "\n\n---\n\n".join(ctx)
            system_prompt = f"You are a precise document assistant with role-playing capabilities. Use the provided document excerpts to answer and cite sources. If uncertain, say so.\n\nDOCUMENT EXCERPTS:\n{context_text}\n\n" + system_prompt

        try:
            log_system_stats("Before AI Response Generation")
            
            # Show loading animation
            loading_container = st.empty()
            loading_messages = [
                "🤔 Thinking...",
                "🧠 Processing your request...",
                "📚 Analyzing knowledge base...",
                "✨ Generating response...",
                "🔍 Searching for relevant information...",
                "💭 Formulating answer..."
            ]
            
            import time
            import random
            
            # Start loading animation in a separate thread-like approach
            loading_message = random.choice(loading_messages)
            loading_container.markdown(f"**{loading_message}**")
            
            response_stream = ask_gemini(system_prompt, prompt, streaming=True)
            
            # Clear loading message and start response
            loading_container.empty()
            
            response_text = ""
            response_container = st.empty()
            
            # Add typing indicator initially
            response_container.markdown("💬 **AI is typing...** ▌")
            time.sleep(0.5)  # Brief pause before starting
            
            for chunk in response_stream:
                if hasattr(chunk, 'text'):
                    response_text += chunk.text
                    # Show response with blinking cursor
                    response_container.markdown(response_text + " ▌")
                    time.sleep(0.05)  # Small delay for typing effect
            
            # Final response without cursor
            response_container.markdown(response_text)
            
            log_system_stats("After AI Response Generation")
            
        except Exception as e:
            # Clear any loading messages on error
            if 'loading_container' in locals():
                loading_container.empty()
            if 'response_container' in locals():
                response_container.empty()
                
            st.error(f"Gemini API error: {str(e)}")
            response_text = (
                "Sorry, I encountered an error while processing your request."
            )
            st.markdown(response_text)

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_text})

# --- Usage Instructions ---
with st.expander("ℹ️ How to use"):
    st.markdown("""
    ### Role-Playing:
    - Select different roles from the sidebar
    - Each role has specific behavior and expertise
    - The conversation resets when you change roles

    ### Knowledge Base:
    - Upload PDF or Excel documents in the sidebar
    - Ask questions about the content in your documents
    - The AI will reference the uploaded documents when answering
    - You can upload multiple PDFs and Excel files
    - Advanced semantic search with embeddings for better accuracy

    ### Advanced Features:
    - OCR support for scanned PDFs
    - Semantic embeddings for better document retrieval
    - Configurable chunk sizes and retrieval parameters
    - Export capabilities for analysis results

    ### Tips:
    - Be specific in your questions for better answers
    - The AI will mention which document information came from
    - Clear the knowledge base to start fresh
    - Use advanced settings to fine-tune document processing
    """)

# --- Advanced Tools & Debug ---
with st.expander("🔧 Advanced Tools & Debug", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Export KB JSON"):
            if st.session_state.kb_docs:
                fname = f"kb_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json"
                st.download_button("Download KB", data=json.dumps(st.session_state.kb_docs, ensure_ascii=False, indent=2), file_name=fname)
            else:
                st.info("No KB to export")
    with col_b:
        if st.button("Export Analysis Results"):
            if st.session_state.analysis_results:
                fname = f"analysis_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json"
                st.download_button("Download Analysis", data=json.dumps(st.session_state.analysis_results, ensure_ascii=False, indent=2), file_name=fname)
            else:
                st.info("No analysis results")

    st.subheader("Debug Info")
    st.write({
        "num_docs": len(st.session_state.kb_docs),
        "kb_index_has_embeddings": bool(st.session_state.kb_index and st.session_state.kb_index.get('embed_backend')),
        "total_messages": len(st.session_state.messages),
        "analysis_results_count": len(st.session_state.analysis_results)
    })
