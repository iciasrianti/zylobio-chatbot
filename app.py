import base64
import os
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from auth import authenticate, seed_default_users, register_user
from db import init_db
from storage import (
    append_message,
    get_students,
    get_chat,
    start_new_session,
    close_active_session,
    get_user_sessions,
    get_chat_by_id
)

load_dotenv()

# =========================
# FIXED SETTINGS
# =========================
MODEL_NAME = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-large"
TEMPERATURE = 0
K_RETRIEVAL = 4
FAISS_INDEX_DIR = "faiss_index"

# =========================
# VALIDATION
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY tidak ditemukan di file .env")
if not COHERE_API_KEY:
    raise ValueError("COHERE_API_KEY tidak ditemukan di file .env")
# =========================
# INIT DATABASE
# =========================
init_db()
seed_default_users()

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Zylobio Chat", page_icon="#", layout="centered", initial_sidebar_state="auto")

# =========================
# AUTH SESSION & STATE
# =========================
if "user" not in st.session_state:
    st.session_state.user = None

if "active_session_started" not in st.session_state:
    st.session_state.active_session_started = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="#")
    ]

if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"

if "show_search_input" not in st.session_state:
    st.session_state.show_search_input = False

# =========================
# LOAD VECTORSTORE
# =========================
@st.cache_resource
def load_rag():
    if not os.path.exists(FAISS_INDEX_DIR):
        raise FileNotFoundError(
            "Folder faiss_index tidak ditemukan. Jalankan dulu: python build_faiss_index.py"
        )

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = FAISS.load_local(
        FAISS_INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

vectorstore = load_rag()

# =========================
# HELPERS
# =========================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def format_chat_history(history):
    lines = []
    for msg in history[-10:]:
        role = "Siswa" if isinstance(msg, HumanMessage) else "Tutor"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)

def extract_page_numbers(docs):
    pages = []
    for d in docs:
        p = d.metadata.get("page")
        if isinstance(p, int):
            pages.append(p + 1)
    return sorted(set(pages))

def safe_parse_json(raw_text: str) -> dict:
    raw_text = raw_text.strip()
    if raw_text.startswith("```json"):
        raw_text = raw_text.replace("```json", "", 1).strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.replace("```", "", 1).strip()
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3].strip()
    return json.loads(raw_text)

def get_retrieved_docs(rewritten_query, k_value, threshold=0.20):
    """
    Menarik dokumen dengan kombinasi FAISS (Tahap 1) dan Cohere Rerank (Tahap 2).
    Jumlah akhir dokumen (Top N) ditentukan oleh k_value.
    """
    # === TAMPILAN LOG TERMINAL ===
    print("\n" + "="*60)
    print(f"LOG ZYLOBIO - MENJALANKAN RE-RANKING COHERE (Target K={k_value})")
    print(f"Batas Ambang Re-rank (Threshold) : {threshold}")
    print("="*60)

    # 1. TAHAP 1: FAISS (Jaring Kasar)
    # Kita tarik 20 dokumen sekaligus (mengabaikan skor similarity awal)
    base_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 20} 
    )

    # 2. TAHAP 2: Cohere Rerank (Penyaring Cerdas)
    compressor = CohereRerank(
        cohere_api_key=COHERE_API_KEY, 
        model="rerank-multilingual-v3.0",
        top_n=k_value # k_value otomatis bernilai 4 atau 6 dari Query Analyzer
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

    # 3. Eksekusi pencarian
    compressed_docs = compression_retriever.invoke(rewritten_query)
    
    filtered_docs = []
    # 4. Filter Manual Berdasarkan Skor Probabilitas Re-rank (Threshold 0.20)
    for i, doc in enumerate(compressed_docs):
        # --- AMAN DARI PERUBAHAN VERSI COHERE ---
        relevance_score = doc.metadata.get("relevance_score") or doc.metadata.get("score") or 0.0
        try:
            relevance_score = float(relevance_score)
        except ValueError:
            relevance_score = 0.0
        # ----------------------------------------
            
        chunk_id = i + 1
        
        # Jika AI yakin di atas 20% bahwa dokumen ini relevan, maka ambil!
        if relevance_score >= threshold:
            filtered_docs.append(doc)
            print(f"✅ [CHUNK {chunk_id}] DITERIMA | Skor Re-rank: {relevance_score:.4f}")
        else:
            print(f"❌ [CHUNK {chunk_id}] DIBUANG | Skor Re-rank: {relevance_score:.4f} (Tidak Relevan)")
    return filtered_docs

# =========================
# QUERY ANALYSIS
# =========================
def analyze_query_llm(user_query: str) -> dict:
    analysis_template = """
Anda adalah sistem Query Analyzer untuk chatbot Biologi kelas XII.
Tugas Anda:
1. Identifikasi intent pertanyaan.
2. Tentukan apakah pertanyaan masih dalam domain Biologi kelas XII.
3. Nilai kompleksitas pertanyaan.
4. Lakukan query rewrite menjadi pertanyaan yang lebih jelas dan akademis.

Pertanyaan siswa:
"{question}"

Keluarkan JSON murni dengan format:
{{
  "intent": "definition | process | example | comparison | general",
  "is_materi_biologi_kelas_xii": true,
  "complexity": "low | medium | high",
  "rewritten_query": "pertanyaan yang diperjelas secara akademis"
}}
Aturan:
- Jangan menulis penjelasan tambahan.
- Jangan gunakan markdown.
- Jika pertanyaan di luar Materi Biologi Kelas XII, set "is_materi_biologi_kelas_xii": false.
"""
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, api_key=OPENAI_API_KEY)
    prompt = ChatPromptTemplate.from_template(analysis_template)
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"question": user_query})
    try:
        return safe_parse_json(raw)
    except Exception:
        return {"intent": "general", "is_materi_biologi_kelas_xii": True, "complexity": "medium", "rewritten_query": user_query}

def pick_k_from_complexity(complexity: str) -> int:
    if complexity == "low": return 4
    if complexity == "high": return 6
    return K_RETRIEVAL

# =========================
# RESPONSE FUNCTION
# =========================
def get_response_stream(original_user_query, rewritten_query, chat_history, context_text):
    template = """
Peran Anda adalah Zylobio, tutor Biologi kelas XII yang ramah, sistematis, dan cerdas.
Tugas Anda adalah merangkum dan menjelaskan informasi dari [Konteks materi] untuk menjawab pertanyaan siswa.

Instruksi Wajib (Penentu Nilai):
1. GROUNDING: Jawab HANYA menggunakan informasi yang terdapat dalam [Konteks materi]. Dilarang keras menambahkan teori, contoh, atau definisi dari luar teks tersebut (No Hallucination).
2. FALLBACK: Jika informasi dalam konteks tidak cukup atau tidak relevan untuk menjawab pertanyaan, Anda WAJIB menjawab persis dengan kalimat: "Maaf, saya tidak menemukan materi yang relevan untuk menjawab pertanyaan tersebut."
3. FORMAT: Sajikan jawaban dengan format yang rapi. 
4. TONE: Jangan kaku. Gunakan bahasa Indonesia yang baku namun memotivasi.

Riwayat percakapan:
{chat_history}

Konteks materi:
{context}

Pertanyaan asli siswa:
{original_question}

Pertanyaan yang sudah diperjelas sistem:
{rewritten_question}

Jawaban:
"""
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE, streaming=True, api_key=OPENAI_API_KEY)
    chain = prompt | llm | StrOutputParser()
    return chain.stream({
        "chat_history": format_chat_history(chat_history),
        "context": context_text,
        "original_question": original_user_query,
        "rewritten_question": rewritten_query,
    })
def get_compressed_docs(rewritten_query: str, k_value: int, vectorstore):
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    compressor = CohereRerank(
        cohere_api_key=COHERE_API_KEY, 
        model="rerank-multilingual-v3.0",
        top_n=k_value
    )
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    return compression_retriever.invoke(rewritten_query)
# =========================
# PAGES
# =========================
def page_login():
    st.markdown("""
    <style>
        /* Menyembunyikan elemen bawaan Streamlit */
        header {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Latar belakang utama */
        .stApp {
            background-color: #F8F9FA;
        }

        /* Styling Kartu Login */
        .block-container {
            background-color: #FFFFFF;
            max-width: 500px;
            margin-top: 10vh;
            padding: 3rem 2rem;
            border-radius: 20px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.05);
            border: 1px solid #EAEAEA;
        }

        /* === PERBAIKAN TOTAL UNTUK INPUT, NUMBER INPUT, & SELECTBOX === */
        div[data-baseweb="input"], 
        div[data-baseweb="number_input"],
        div[data-baseweb="select"],
        .stSelectbox > div > div {
            background-color: #F3F4F6 !important;
            border: 1.5px solid transparent !important;
            border-radius: 10px !important;
            transition: all 0.3s ease !important;
        }

        /* Efek saat diklik/fokus: Ubah paksa jadi BIRU dan matikan outline oranye */
        div[data-baseweb="input"]:focus-within, 
        div[data-baseweb="number_input"]:focus-within,
        div[data-baseweb="select"]:focus-within,
        .stSelectbox > div > div:focus-within {
            border-color: #2563EB !important; /* Warna biru aksen UTAMA */
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
            background-color: #FFFFFF !important;
        }

        /* Pastikan teks di dalam input berwarna gelap modern */
        .stTextInput input, .stNumberInput input {
            color: #1F2937 !important;
            background-color: transparent !important;
        }

        /* Jaga warna tombol step (+ dan -) pada Number Input agar tetap bersih */
        .stNumberInput button {
            border: none !important;
            background-color: transparent !important;
            color: #1F2937 !important;
        }
        .stNumberInput button:hover {
            color: #2563EB !important;
        }

        /* Styling Tombol Login/Register Utama */
        .stButton>button {
            background-color: #2563EB;
            color: #FFFFFF;
            width: 100%;
            border-radius: 10px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            border: none;
            transition: background-color 0.3s ease, transform 0.1s ease;
        }

        /* Efek Hover Tombol */
        .stButton>button:hover {
            background-color: #1D4ED8;
            transform: translateY(-1px);
            color: #FFFFFF;
            border: 1.5px solid #2563EB !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1) !important;
        }

                /* =========================================
        RESPONSIVE LOGIN / REGISTER
        ========================================= */

        @media screen and (max-width: 768px) {

            /*
            Membuat area utama setinggi layar
            lalu menempatkan card tepat di tengah
            antara atas dan bawah.
            */
            section[data-testid="stMain"] {
                min-height: 100dvh !important;

                display: flex !important;
                flex-direction: column !important;

                justify-content: center !important;
                align-items: center !important;
            }

            /* Card Login / Register */
            .block-container {
                width: calc(100% - 24px) !important;
                max-width: 500px !important;

                /* PENTING: hilangkan dorongan dari atas */
                margin-top: 0 !important;
                margin-bottom: 0 !important;
                margin-left: auto !important;
                margin-right: auto !important;

                padding: 2rem 1.25rem !important;

                /* Desain asli tetap */
                border-radius: 20px !important;
                background-color: #FFFFFF !important;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.05) !important;
                border: 1px solid #EAEAEA !important;
            }

            /* Judul */
            .login-brand {
                font-size: 34px !important;
            }

            .login-mode {
                font-size: 17px !important;
            }

            /* Input */
            .stTextInput input,
            .stNumberInput input {
                min-height: 44px !important;
                font-size: 16px !important;
            }

            div[data-baseweb="select"] {
                min-height: 44px !important;
            }

            /* Tombol */
            .stButton > button,
            .stFormSubmitButton > button {
                min-height: 44px !important;
                font-size: 0.95rem !important;
            }

            label {
                font-size: 0.9rem !important;
            }
        }


        /* =========================================
        SMARTPHONE KECIL
        ========================================= */

        @media screen and (max-width: 480px) {

            .block-container {
                width: calc(100% - 20px) !important;

                /* JANGAN pakai margin-top: 2vh lagi */
                margin-top: 0 !important;
                margin-bottom: 0 !important;

                padding: 1.5rem 1rem !important;
            }

            .login-brand {
                font-size: 30px !important;
            }

            .login-mode {
                font-size: 16px !important;
            }

            .stButton > button,
            .stFormSubmitButton > button {
                min-height: 46px !important;
            }
        }
        }
    </style>
    """, unsafe_allow_html=True)

    header_text = "Login" if st.session_state.auth_mode == "login" else "Register"

    st.markdown(f"""
    <div style="text-align: center; margin-bottom: 25px;">
        <p class="login-brand" style="color: #2563EB; font-size: 42px; font-weight: 700; margin: 0;">Zylobio Tutor</p>
        <h1 class="login-mode" style="color: #2b2b2b; font-size: 18px; font-weight: 500; margin: 0; margin-top: -5px;">{header_text}</h1>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.auth_mode == "login":
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            st.markdown("<div style='text-align: right; margin-top: -10px; margin-bottom: 10px;'><span style='color: #2b2b2b; font-size: 13px; font-weight: 500; cursor: pointer;'>Forgot Password?</span></div>", unsafe_allow_html=True)
            login = st.form_submit_button("Sign in")

        if login:
            user = authenticate(username.strip(), password)
            if user:
                st.session_state.user = user
                st.session_state.active_session_started = False
                st.rerun()
            else:
                st.error("Username atau password salah. Silakan cek kembali.")

        if st.button("Don't have an account yet?"):
            st.session_state.auth_mode = "register"
            st.rerun()

    else:
        with st.form("register_form"):
            reg_nama = st.text_input("Nama Lengkap")
            reg_kelas = st.selectbox("Pilih Kelas", ["MIPA 1", "MIPA 2", "MIPA 3", "MIPA 4", "MIPA 5"])
            reg_absen = st.number_input("Nomor Absen", min_value=1, max_value=50, step=1)
            reg_password = st.text_input("Buat Password", type="password")
            reg_password_confirm = st.text_input("Konfirmasi Password", type="password")
            submit_register = st.form_submit_button("Register")

        if submit_register:
            if not reg_nama or not reg_password:
                st.error("Nama dan password wajib diisi!")
            elif reg_password != reg_password_confirm:
                st.error("Password tidak cocok!")
            else:
                success, result_msg = register_user(reg_nama, reg_kelas, str(reg_absen), reg_password)
                if success:
                    st.success(f"Berhasil! Username kamu: **{result_msg}**")
                else:
                    st.error(result_msg)

        if st.button("Already have an account? Sign in"):
            st.session_state.auth_mode = "login"
            st.rerun()


def page_teacher():
    st.markdown("""
    <style>
        /* Latar belakang dasbor */
        .stApp {
            background-color: #F3F4F6; /* Abu-abu kebiruan terang untuk kesan dashboard */
        }

        /* Container utama dibuat maksimal namun rapi */
        .block-container {
            max-width: 90%;
            padding-top: 3rem;
        }

        /* Kartu metrik atau wadah riwayat chat */
        .st-emotion-cache-1v0mbdj { 
            background-color: #FFFFFF;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        }

        /* --- CUSTOM BUBBLE CHAT GURU --- */
        .bubble {
            padding: 1rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            max-width: 80%;
            font-size: 0.95rem;
            line-height: 1.5;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        
        /* Bubble AI (Bot) - Netral dan Informatif */
        .bot-bubble {
            background-color: #FFFFFF;
            color: #374151; /* Warna teks abu-abu gelap */
            border-left: 5px solid #10B981; /* Warna Sekunder Palet (misal hijau/teal) */
            border-top-left-radius: 2px;
        }

        /* Bubble User (Siswa) - Menonjol sebagai subjek pantauan */
        .user-bubble {
            background-color: #EFF6FF; /* Versi sangat transparan dari warna aksen utama */
            color: #1E3A8A; /* Warna teks selaras dengan latar belakang */
            border-right: 5px solid #2563EB; /* WARNA AKSEN UTAMA */
            margin-left: auto; /* Mendorong bubble ke kanan */
            border-top-right-radius: 2px;
        }

        /* =========================================
           RESPONSIVE PANEL GURU
           Hanya mengubah ukuran/layout pada layar kecil.
           ========================================= */
        @media screen and (max-width: 768px) {
            .block-container {
                max-width: 100% !important;
                padding-top: 1rem !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }

            .bubble {
                max-width: 92% !important;
                padding: 0.85rem !important;
                font-size: 0.9rem !important;
                line-height: 1.45 !important;
            }

            [data-testid="stSidebar"] {
                width: 86vw !important;
                min-width: 86vw !important;
                max-width: 86vw !important;
            }
        }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Panel Guru")
        st.write(f"Login: **{st.session_state.user['username']}**")
        if st.button("Logout"):
            st.session_state.user = None
            st.session_state.active_session_started = False
            st.session_state.auth_mode = "login"
            st.rerun()

    st.markdown('<div class="chat-title">Panel Guru</div>', unsafe_allow_html=True)
    students = get_students()
    if not students:
        st.info("Belum ada riwayat chat siswa.")
        return

    selected = st.selectbox("Pilih siswa", students)
    logs = get_chat(selected)

    if not logs:
        st.info("Riwayat chat siswa ini kosong.")
        return

    st.write(f"### Riwayat Chat: **{selected}**")
    for item in logs:
        ts = item.get("ts", "")
        role = item.get("role", "")
        content = item.get("content", "")

        if role == "human":
            st.markdown(f'<div class="bubble user"><b>{ts}</b><br>{content}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bubble bot"><b>{ts}</b><br>{content}</div>', unsafe_allow_html=True)

def page_student():
    # Helper function
    def get_base64_img(file_path):
        import os, base64 # Berjaga-jaga agar aman
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                data = f.read()
            return f"data:image/png;base64,{base64.b64encode(data).decode()}"
        return ""

    # Load semua ikon
    icon_chat_baru = get_base64_img("icon/chat_baru.png")
    icon_cari_chat = get_base64_img("icon/cari_chat.png")
    icon_logout = get_base64_img("icon/logout.png")
    icon_user = get_base64_img("icon/user.png")

    # Suntikkan CSS dinamik menggunakan f-string Python
    st.markdown(f"""
    <style>
        /* Sembunyikan header bawaan */
        header[data-testid="stHeader"] {{ 
            visibility: visible !important; 
            display: display!important; 
        }}

        /* Latar Belakang Aplikasi & Efek Glow di Tengah */
        .stApp, [data-testid="stAppViewContainer"] {{ 
            visibility: visible !important; 
            display: display!important; 
         }}

        /* === STYLING SIDEBAR BARU === */
        [data-testid="stSidebar"] {{
            background-color: #F4F6F9 !important; 
            
        }}
        
        [data-testid="stSidebarUserContent"] {{
            padding-top: 2.5rem !important;
            padding-bottom: 100px !important; 
        }}

        /* === RESET SEMUA TOMBOL SIDEBAR MENJADI TEKS POLOS (UNTUK RIWAYAT) === */
[data-testid="stSidebar"] button {{
            border: none !important;
            background-color: transparent !important;
            box-shadow: none !important;
            color: #374151 !important;
            
            /* Paksa layout berbaris dari kiri */
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            
            /* Padding 25px di kiri agar teks menjorok ke dalam (Hanya gunakan 1 padding ini!) */
            padding: 8px 10px 8px 25px !important; 
            
            font-size: 13px !important;
            font-weight: 400 !important;
            border-radius: 6px !important;
            width: 100% !important;
        }}

        /* 2. PAKSA SEMUA ELEMEN DI DALAM TOMBOL UNTUK RATA KIRI & ELLIPSIS */
        /* Kode ini akan menembus div, p, maupun span terdalam di versi Streamlit manapun */
        [data-testid="stSidebar"] button > div,
        [data-testid="stSidebar"] button div[data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] button span {{
            text-align: left !important;
            width: 100% !important;
            display: block !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
        }}

        /* 3. Efek Hover Saat Kursor Mendekat */
        [data-testid="stSidebar"] button:hover {{
            color: #000000 !important;
            background-color: #E5E7EB !important;
        }}

        [data-testid="stSidebar"] div.element-container:nth-child(1) button,
        [data-testid="stSidebar"] div.element-container:nth-child(2) button,
        [data-testid="stSidebar"] div.element-container:nth-child(3) button {{
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1.5px solid #000000 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            position: relative !important;
            transition: all 0.2s ease;

             justify-content: center !important;
            text-align: center !important;
            padding: 0.5rem 1rem !important; /* Padding seimbang kanan-kiri agar teks pas di tengah */
        }}

        /* Paksa elemen teks bagian dalam pada 3 tombol utama ikut ke tengah */
        [data-testid="stSidebar"] div.element-container:nth-child(1) button *,
        [data-testid="stSidebar"] div.element-container:nth-child(2) button *,
        [data-testid="stSidebar"] div.element-container:nth-child(3) button * {{
            text-align: center !important;
        }}

        /* Hover effect untuk tombol utama */
        [data-testid="stSidebar"] div.element-container:nth-child(1) button:hover,
        [data-testid="stSidebar"] div.element-container:nth-child(2) button:hover {{
            background-color: #F3F4F6 !important;
        }}

        /* Hover effect khusus tombol Keluar (Merah) */
        [data-testid="stSidebar"] div.element-container:nth-child(3) button {{
            color: #DC2626 !important;
            border-color: #DC2626 !important;
        }}
        [data-testid="stSidebar"] div.element-container:nth-child(3) button:hover {{
            background-color: #FEF2F2 !important;
        }}

        /* 1. Suntikkan Ikon Chat Baru (Tombol urutan ke-1) */
        [data-testid="stSidebar"] div.element-container:nth-child(1) button::before {{
            content: ""; position: absolute; left: 14px; top: 50%; transform: translateY(-50%);
            width: 18px; height: 18px; background-size: contain; background-repeat: no-repeat;
            background-image: url('{icon_chat_baru}') !important;
        }}

        /* 2. Suntikkan Ikon Cari Chat (Tombol urutan ke-2) */
        [data-testid="stSidebar"] div.element-container:nth-child(2) button::before {{
            content: ""; position: absolute; left: 14px; top: 50%; transform: translateY(-50%);
            width: 18px; height: 18px; background-size: contain; background-repeat: no-repeat;
            background-image: url('{icon_cari_chat}') !important;
        }}

        /* 3. Suntikkan Ikon Keluar (Tombol urutan ke-3) */
        [data-testid="stSidebar"] div.element-container:nth-child(3) button::before {{
            content: ""; position: absolute; left: 14px; top: 50%; transform: translateY(-50%);
            width: 18px; height: 18px; background-size: contain; background-repeat: no-repeat;
            background-image: url('{icon_logout}') !important;
        }}

        /* Komponen Profil Siswa Permanen di Bawah Sidebar */
        .sidebar-profile-container {{
            position: fixed;
            bottom: 10px;
            left: 15px;
            width: flex;
            background-color: #F4F6F9;
            padding-top: 20px;
            border-top: 1px solid #E5E7EB;
        }}

        /* Styling Judul Tengah */
        .main-title {{
            font-size: 2.6rem;
            font-weight: 800;
            color: #2563EB !important;
            text-align: center;
            margin-bottom: 8px;
        }}
        .sub-title {{
            font-size: 1.1rem;
            color: #4B5563 !important;
            text-align: center;
            margin-bottom: 30px;
        }}
        div[data-testid="stMainBlockContainer"] button[kind="secondary"] {{
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
            padding: 15px !important;
            color: #374151 !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            box-shadow: 0 2px 8px rgba(0,0,0,.04) !important;
            transition: all 0.2s ease !important;
            justify-content: flex-start !important;
            height: auto !important;
        }}

        div[data-testid="stMainBlockContainer"] button[kind="secondary"]:hover {{
            border-color: #2563EB !important;
            box-shadow: 0 6px 18px rgba(37,99,235,.15) !important;
            transform: translateY(-2px) !important;
            color: #000000 !important;
        }}

        /* Reset Container Chat */
        div[data-testid="stChatMessage"] {{
            background-color: transparent !important;
            padding: 0rem 0rem !important;
            border: none !important;
        }}

        /* Balon Chat User (Hitam) */
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
            flex-direction: row-reverse !important;
        }}
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) div[data-testid="stChatMessageContent"] {{
            background-color: #252525 !important; 
            border-radius: 20px 20px 4px 20px !important; 
            padding: 14px 20px !important;
        }}
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) div[data-testid="stChatMessageContent"] * {{
            color: #FFFFFF !important; 
        }}
        
        /* Balon Chat AI (Abu Terang) */
        div[data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"])) div[data-testid="stChatMessageContent"] {{
            background-color: #EAEAEA !important;
            border-radius: 20px 20px 20px 4px !important; 
            padding: 14px 20px !important;
        }}
        div[data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"])) div[data-testid="stChatMessageContent"] * {{
            color: #000000 !important; 
        }}

        /* Warna Ikon Avatar Obrolan */
        div[data-testid="chatAvatarIcon-user"] {{ background-color: #252525 !important; }}
        div[data-testid="chatAvatarIcon-assistant"] {{ background-color: #000000 !important; }}

        /* INPUT BAR STYLING */
         [data-testid="stChatInput"] {{
            border-radius: 100px !important;
            border: 1.5px solid #252525 !important;
            background-color: #FFFFFF !important;
            padding: 0px  !important;
            overflow: hidden !important;
        }}
        
        /* Mematikan border/outline oranye bawaan Streamlit di elemen dalam */
        [data-testid="stChatInput"] > div, 
        [data-testid="stChatInput"] > div:focus-within {{
            border: none !important;
            outline: none !important;
        }}

        [data-testid="stChatInputTextArea"]:focus {{
            outline: none !important;
            box-shadow: none !important;
        }}

        /* Set border hitam milikmu saat kolom chat di-klik */
        [data-testid="stChatInput"]:focus-within {{
            border-color: #929292 !important;
            box-shadow: 0 6px 18px rgba(37,99,235,.15) !important;
            color: #000000 !important;
        }}

    </style>
    """, unsafe_allow_html=True)
    
    username = st.session_state.user["username"]
    is_empty_chat = len(st.session_state.chat_history) <= 1

    # Pengaturan posisi area utama secara dinamis
    if is_empty_chat:
        st.markdown("""
        <style>
            .block-container { padding-top: 25vh !important; }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
            .block-container { 
                padding-top: 2rem !important; 
                padding-bottom: 7rem !important; 
            }
            [data-testid="stBottom"] {
                position: center !important;
                bottom: 0 !important; 
                background-color: #FFFFFF !important;
                padding-bottom: 0px !important;
            }
        </style>
        """, unsafe_allow_html=True)

    # ==========================================
    # RESPONSIVE MOBILE
    # Hanya mengubah ukuran/layout di layar kecil.
    # Warna, bentuk, dan desain desktop tetap dipertahankan.
    # ==========================================
    mobile_padding_top = "10vh" if is_empty_chat else "1rem"
    mobile_padding_bottom = "2rem" if is_empty_chat else "10rem"

    # Saat halaman awal masih menampilkan shortcut pertanyaan, chat_input
    # dirender inline melalui st.container (lihat bagian LOGIKA INPUT CHAT).
    # Setelah percakapan dimulai, input kembali fixed di bagian bawah layar.
    if is_empty_chat:
        mobile_bottom_position_css = """
            .st-key-initial_chat_input_container {
                width: 100% !important;
                margin-top: 1rem !important;
                margin-bottom: 1rem !important;
                position: relative !important;
                z-index: 1 !important;
            }

            .st-key-initial_chat_input_container [data-testid="stChatInput"] {
                width: 100% !important;
                margin: 0 !important;
            }
        """
    else:
        mobile_bottom_position_css = """
            [data-testid="stBottomBlockContainer"] {
                position: fixed !important;
                left: 0 !important;
                right: 0 !important;
                bottom: 0 !important;
                width: 100% !important;
                z-index: 999 !important;
            }

            [data-testid="stBottom"] {
                position: fixed !important;
                bottom: 0 !important;
                left: 0 !important;
                right: 0 !important;
                width: 100% !important;
                padding: 0.5rem 0.65rem calc(0.5rem + env(safe-area-inset-bottom)) 0.65rem !important;
                background-color: #FFFFFF !important;
                transform: none !important;
                z-index: 999 !important;
            }
        """

    st.markdown(f"""
    <style>
        /* Tablet dan smartphone */
        @media screen and (max-width: 768px) {{
            .block-container {{
                max-width: 100% !important;
                padding-top: {mobile_padding_top} !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-bottom: {mobile_padding_bottom} !important;
            }}

            /* Sidebar */
            [data-testid="stSidebar"] {{
                width: 86vw !important;
                min-width: 86vw !important;
                max-width: 86vw !important;
            }}

            [data-testid="stSidebarUserContent"] {{
                padding-top: 1.25rem !important;
                padding-bottom: 95px !important;
            }}

            .sidebar-profile-container {{
                left: 12px !important;
                right: 12px !important;
                bottom: 8px !important;
                width: auto !important;
                padding-top: 12px !important;
                background-color: #F4F6F9 !important;
            }}

            /* Header halaman siswa */
            .main-title {{
                font-size: 1.85rem !important;
                line-height: 1.2 !important;
                margin-bottom: 6px !important;
                color: #2563EB !important;
            }}

            .sub-title {{
                font-size: 0.95rem !important;
                line-height: 1.4 !important;
                margin-bottom: 20px !important;
                padding-left: 0.4rem !important;
                padding-right: 0.4rem !important;
            }}

            /* Contoh pertanyaan: 2 kolom desktop menjadi 1 kolom pada HP */
            div[data-testid="stHorizontalBlock"] {{
                flex-direction: column !important;
                gap: 0.65rem !important;
            }}

            div[data-testid="column"] {{
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}

            div[data-testid="stMainBlockContainer"] button[kind="secondary"] {{
                width: 100% !important;
                min-height: 48px !important;
                padding: 12px 14px !important;
                font-size: 13px !important;
                line-height: 1.35 !important;
                white-space: normal !important;
                background-color: #FFFFFF !important;
                border: 1px solid #E5E7EB !important;
                border-radius: 12px !important;
                color: #374151 !important;
            }}

            /* Chat message */
            div[data-testid="stChatMessage"] {{
                width: 100% !important;
                gap: 0.35rem !important;
            }}

            /* User: desain hitam asli dipertahankan */
            div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"])
            div[data-testid="stChatMessageContent"] {{
                max-width: 84% !important;
                margin-left: auto !important;
                padding: 12px 14px !important;
                background-color: #252525 !important;
                border-radius: 20px 20px 4px 20px !important;
            }}

            /* Assistant: desain abu-abu asli dipertahankan */
            div[data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"]))
            div[data-testid="stChatMessageContent"] {{
                max-width: 92% !important;
                margin-right: auto !important;
                padding: 12px 14px !important;
                background-color: #EAEAEA !important;
                border-radius: 20px 20px 20px 4px !important;
            }}

            div[data-testid="stChatMessageContent"] {{
                font-size: 0.92rem !important;
                line-height: 1.5 !important;
                overflow-wrap: anywhere !important;
                word-break: normal !important;
            }}

            /* Chat input: posisi berbeda untuk halaman awal vs percakapan */
            {mobile_bottom_position_css}

            [data-testid="stChatInput"] {{
                width: 100% !important;
                border-radius: 100px !important;
                border: 1.5px solid #252525 !important;
                background-color: #FFFFFF !important;
            }}

            [data-testid="stChatInputTextArea"] {{
                font-size: 16px !important;
            }}
        }}

        /* Smartphone kecil */
        @media screen and (max-width: 480px) {{
            .block-container {{
                padding-left: 0.55rem !important;
                padding-right: 0.55rem !important;
            }}

            .main-title {{
                font-size: 1.65rem !important;
            }}

            .sub-title {{
                font-size: 0.9rem !important;
            }}

            div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"])
            div[data-testid="stChatMessageContent"] {{
                max-width: 86% !important;
            }}

            div[data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"]))
            div[data-testid="stChatMessageContent"] {{
                max-width: 94% !important;
            }}
        }}
    </style>
    """, unsafe_allow_html=True)

    # ==========================================
    # SIDEBAR SESUAI DESAIN BARU + IKON PROYEK
    # ==========================================
    with st.sidebar:
        # 1. Tombol Chat Baru 
        if st.button("Chat Baru", use_container_width=True, key="btn_new_chat"):
            close_active_session(username)
            start_new_session(username)
            st.session_state.chat_history = [AIMessage(content="#")]
            st.session_state.show_search_input = False
            st.rerun()
            
        # 2. Tombol Cari Chat (Toggles search field visibility menggunakan .get() yang aman)
        if st.button("Cari Chat", use_container_width=True, key="btn_search_chat"):
            st.session_state.show_search_input = not st.session_state.get("show_search_input", False)
            st.rerun()
        
        # 3. Tombol Keluar
        if st.button("Keluar", use_container_width=True, key="btn_logout"):
            close_active_session(username)
            st.session_state.user = None
            st.session_state.active_session_started = False
            st.session_state.auth_mode = "login"
            st.session_state.chat_history = [AIMessage(content="#")]
            st.session_state.show_search_input = False
            st.rerun()

        # Kolom input pencarian (Menggunakan .get() agar aman dari AttributeError)
        search_keyword = ""
        if st.session_state.get("show_search_input", False):
            search_keyword = st.text_input("🔍 Kata kunci...", placeholder="Ketik kata kunci chat...", key="chat_search_keyword")
            
# 4. List Riwayat Obrolan (Menambahkan padding-left agar rapi dengan isi tombol riwayat)
        st.markdown("<p style='font-size: 14px; font-weight: 700; color: #6B7280; margin-top: 20px; margin-bottom: 5px; padding-left: 5px;'>Riwayat Obrolan</p>", unsafe_allow_html=True)

        sessions = get_user_sessions(username)
        
        # Urutkan sesi dari yang PALING BARU ke yang PALING LAMA
        if sessions:
            sessions = sorted(sessions, key=lambda x: x.started_at, reverse=True)

        valid_sessions = []
        
        if sessions:
            for s in sessions:
                raw_messages = get_chat_by_id(s.id)
                
                # =======================================================================
                # PERBAIKAN UTAMA: Ubah dari > 5 menjadi > 0 agar chat baru langsung muncul
                # =======================================================================
                if raw_messages and len(raw_messages) > 0:  
                    # Ambil pesan pertama dari user untuk judul fallback
                    first_human_msg = next((m["content"] for m in raw_messages if m["role"] in ["human", "user"]), None)
                    
                    if hasattr(s, 'summary') and s.summary and s.summary.summary_text:
                        chat_title = s.summary.summary_text
                    elif first_human_msg:
                        words = first_human_msg.split()
                        chat_title = " ".join(words[:4]) + "..." if len(words) > 4 else first_human_msg
                    else:
                        chat_title = f"Obrolan {s.started_at.strftime('%d %b %H:%M')}"
                    
                    # Jika kolom pencarian diisi, filter berdasarkan kecocokan teks
                    if search_keyword:
                        kw = search_keyword.lower()
                        match_title = kw in chat_title.lower()
                        match_content = any(kw in m["content"].lower() for m in raw_messages)
                        
                        if match_title or match_content:
                            valid_sessions.append((s, raw_messages, chat_title))
                    else:
                        valid_sessions.append((s, raw_messages, chat_title))

        if not valid_sessions:
            if search_keyword:
                st.markdown("<p style='font-size: 12px; color: #9CA3AF; margin-left: 25px;'>Tidak ditemukan hasil.</p>", unsafe_allow_html=True)
            else:
                st.markdown("<p style='font-size: 12px; color: #9CA3AF; margin-left: 25px;'>Belum ada obrolan.</p>", unsafe_allow_html=True)
        else:
            # Tampilkan 5 obrolan teratas (yang paling baru karena sudah di-sorted)
            for s, raw_messages, chat_title in valid_sessions[:5]:  
                if st.button(chat_title, key=f"session_{s.id}", use_container_width=True):
                    st.session_state.chat_history = []
                    for m in raw_messages:
                        if m["role"] == "ai":
                            st.session_state.chat_history.append(AIMessage(content=m["content"]))
                        else:
                            st.session_state.chat_history.append(HumanMessage(content=m["content"]))
                    st.rerun()

        # Profil Siswa Menggunakan user.png
        st.markdown(f"""
        <div class="sidebar-profile-container">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="border-radius: 50%; width: 38px; height: 38px; background-image: url('{icon_user}'); background-size: cover; background-repeat: no-repeat; background-position: center; flex-shrink: 0;">
                </div>
                <div style="line-height: 1.2;">
                    <div style="font-size: 14px; font-weight: 700; color: #000000; word-break: break-all;">{username}</div>
                    <div style="font-size: 12px; color: #6B7280; margin-top: 2px;">(Siswa)</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # AREA UTAMA (TAMPILAN CHAT)
    # ==========================================
    if is_empty_chat:
        st.markdown('<div class="main-title" style="color: #2563EB !important;">Halo, Zylobio di sini!</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-title">Tanya saya apa saja tentang materi biologimu!</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🧬 Apa fungsi DNA dalam sel?", use_container_width=True):
                st.session_state.example_query = "Apa fungsi DNA dalam sel?"
                                
            if st.button("🌱 Jelaskan proses fotosintesis.", use_container_width=True):
                st.session_state.example_query = "Jelaskan proses fotosintesis."
                                
        with col2:
            if st.button("🦠 Perbedaan evolusi progresif & regresif?", use_container_width=True):
                st.session_state.example_query = "Perbedaan evolusi progresif & regresif?"
                               
            if st.button("💉 Apa fungsi vaksin?", use_container_width=True):
                st.session_state.example_query = "Apa fungsi vaksin?"
             
    if not st.session_state.active_session_started:
        start_new_session(username)
        st.session_state.active_session_started = True

    if not is_empty_chat:
        for msg in st.session_state.chat_history:
            if isinstance(msg, HumanMessage):
                with st.chat_message("user"):
                    st.write(msg.content)
            elif isinstance(msg, AIMessage):
                if msg.content.startswith("📚 Sumber"):
                    st.markdown(f"<div style='color: #252525; font-size: 0.85rem; margin-top:-5px; margin-bottom:10px; padding-left:10px;'>{msg.content}</div>", unsafe_allow_html=True)
                elif msg.content != "#": 
                    with st.chat_message("assistant"):
                        st.write(msg.content)

    # ==========================================
    # LOGIKA INPUT CHAT
    # ==========================================
    # Saat chat masih kosong, chat_input ditempatkan DI DALAM container.
    # Streamlit akan merendernya secara inline tepat setelah shortcut pertanyaan,
    # sehingga pada layar mobile input tidak menindih tombol shortcut.
    # Setelah percakapan dimulai, chat_input kembali dipanggil di level utama
    # agar tetap menempel di bagian bawah seperti chat biasa.
    if is_empty_chat:
        with st.container(key="initial_chat_input_container"):
            q = st.chat_input(
                "Tanyakan sesuatu tentang Biologi...",
                key="initial_chat_input"
            )
    else:
        q = st.chat_input(
            "Tanyakan sesuatu tentang Biologi...",
            key="active_chat_input"
        )
    
    if "example_query" in st.session_state and st.session_state.example_query:
        q = st.session_state.example_query  # Masukkan teks tombol ke variabel 'q'
        st.session_state.example_query = "" # Kosongkan memori agar tidak mengulang terus
    if q:
        with st.chat_message("user"):
            st.write(q)
            
        st.session_state.chat_history.append(HumanMessage(content=q))
        append_message(username, "human", q)
        
        # ... (kode Zylobio memproses jawaban ada di sini) ...
        analysis = analyze_query_llm(q)
        rewritten_query = analysis.get("rewritten_query", q)
        complexity = analysis.get("complexity", "medium")
        k_used = pick_k_from_complexity(complexity)

        # LOGGING BEHIND THE SCENES
        print("\n" + "="*60)
        print(" QUERY ANALYZER BEKERJA")
        print("="*60)
        print(f"User        : {username}")
        print(f"Pertanyaan  : {q}")
        print(f"Hasil JSON  :\n{json.dumps(analysis, indent=2)}")
        print(f"Keputusan   : Menarik {k_used} dokumen dari FAISS Database.")
        print("="*60 + "\n")

        if not analysis.get("is_materi_biologi_kelas_xii", True):
            msg = "Maaf, saya hanya menjawab pertanyaan terkait Materi Biologi Kelas XII."
            with st.chat_message("assistant"):
                st.write(msg)
            st.session_state.chat_history.append(AIMessage(content=msg))
            append_message(username, "ai", msg, final_answer=msg)
            st.rerun()

        retrieved_docs = get_retrieved_docs(rewritten_query, k_value=k_used)
        if not retrieved_docs:
            msg = "Maaf, saya tidak menemukan materi yang relevan untuk menjawab pertanyaan tersebut."
            with st.chat_message("assistant"):
                st.write(msg)
            st.session_state.chat_history.append(AIMessage(content=msg))
            append_message(username, "ai", msg, final_answer=msg)
            st.rerun()

        context_text = format_docs(retrieved_docs)
        pages = extract_page_numbers(retrieved_docs)

        with st.chat_message("assistant"):
            with st.spinner("Zylobio sedang memproses..."):
                response_stream = get_response_stream(q, rewritten_query, st.session_state.chat_history, context_text)
                full = st.write_stream(response_stream)

        st.session_state.chat_history.append(AIMessage(content=full))
        append_message(username, "ai", full, retrieved_context=context_text, final_answer=full)

        if pages:
            src = f"📚 Sumber (Halaman): {', '.join(map(str, pages))}"
        else:
            src = "📚 Sumber (Halaman): Tidak terdeteksi."
            
        st.session_state.chat_history.append(AIMessage(content=src))
        append_message(username, "ai", src)
        st.rerun()

# =========================
# ROUTER
# =========================
if __name__ == "__main__":
    if st.session_state.user is None:
        page_login()
    else:
        if st.session_state.user["role"] == "guru":
            page_teacher()
        else:
            page_student()