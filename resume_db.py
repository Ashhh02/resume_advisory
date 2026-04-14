import os
import tempfile
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import sqlite3

# ---------------- DB ----------------
def connect():
    db_path = os.getenv("DB_PATH", "resume_ai.db")
    conn = sqlite3.connect(db_path)
    init_db(conn)
    return conn

def init_db(conn):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            file_name TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS resume_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            resume_id INTEGER,
            chunk_index INTEGER,
            chunk_text TEXT,
            FOREIGN KEY (resume_id) REFERENCES resumes (id)
        )
    """)
    conn.commit()

# ---------------- SAVE ----------------
def save_resume(session_id, filename, chunks):
    conn = connect()
    cur = conn.cursor()

    cur.execute("INSERT INTO resumes (session_id, file_name) VALUES (?,?)",
                (session_id, filename))
    resume_id = cur.lastrowid

    for i, c in enumerate(chunks):
        cur.execute(
            "INSERT INTO resume_chunks (resume_id, chunk_index, chunk_text) VALUES (?,?,?)",
            (resume_id, i, c.page_content)
        )

    conn.commit()
    conn.close()

# ---------------- LOAD ----------------
def load_resume_chunks(session_id):
    conn = connect()
    cur = conn.cursor()

    cur.execute("""
        SELECT c.chunk_text
        FROM resumes r
        JOIN resume_chunks c ON r.id = c.resume_id
        WHERE r.session_id = ?
        ORDER BY c.chunk_index
    """, (session_id,))

    rows = cur.fetchall()
    conn.close()

    return [r[0] for r in rows]

def load_resume_chunks_for_latest_upload():
    conn = connect()
    cur = conn.cursor()

    cur.execute("""
        SELECT chunk_text
        FROM resume_chunks
        ORDER BY id DESC
        LIMIT 10
    """)

    rows = cur.fetchall()
    conn.close()

    return [r[0] for r in rows]

# ---------------- PROCESS PDF ----------------
def process_pdf(file):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp.write(file.read())
    temp.close()

    loader = PyMuPDFLoader(temp.name)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100
    )

    return splitter.split_documents(docs)