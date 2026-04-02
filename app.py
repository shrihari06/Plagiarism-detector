import os
import re
import json
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, abort
)

from werkzeug.utils import secure_filename
from PyPDF2 import PdfReader
import docx

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
APP_TITLE = "Plagiarism Detection | NLP"
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "plagiarism.db")

DEFAULT_ADMIN_EMAIL = "admin@demo.com"
DEFAULT_ADMIN_PASSWORD = "admin123"  # change in production

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXT = {".pdf", ".txt", ".docx"}

# Level thresholds
THRESHOLDS = {
    "CRITICAL": 0.90,
    "HIGH":     0.75,
    "MEDIUM":   0.50,
    "LOW":      0.00
}

# -----------------------------------------------------------------------------
# Flask app
# -----------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "CHANGE_ME_TO_A_RANDOM_SECRET_KEY"
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20MB


# -----------------------------------------------------------------------------
# Database helpers (SQLite)
# -----------------------------------------------------------------------------
def db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = db_conn()
    cur = conn.cursor()

    # Users
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )
    """)

    # Scans
    cur.execute("""
    CREATE TABLE IF NOT EXISTS scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        title TEXT,
        text_a TEXT NOT NULL,
        text_b TEXT NOT NULL,
        score REAL NOT NULL,
        percent INTEGER NOT NULL,
        level TEXT NOT NULL,
        top_matches TEXT
    )
    """)

    # Sources
    cur.execute("""
    CREATE TABLE IF NOT EXISTS sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        filename TEXT NOT NULL,
        saved_path TEXT NOT NULL,
        extracted_text TEXT NOT NULL
    )
    """)

    conn.commit()

    # Seed admin if missing
    cur.execute("SELECT id FROM users WHERE email=?", (DEFAULT_ADMIN_EMAIL,))
    if not cur.fetchone():
        cur.execute(
            "INSERT INTO users (name,email,password) VALUES (?,?,?)",
            ("Admin", DEFAULT_ADMIN_EMAIL, DEFAULT_ADMIN_PASSWORD)
        )
        conn.commit()

    conn.close()

def validate_admin(email, password):
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password))
    row = cur.fetchone()
    conn.close()
    return row

def insert_source(filename, saved_path, extracted_text):
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO sources (created_at, filename, saved_path, extracted_text)
        VALUES (?, ?, ?, ?)
    """, (
        datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        filename,
        saved_path,
        extracted_text
    ))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid

def list_sources(limit=200):
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM sources ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

def insert_scan(title, text_a, text_b, score, percent, level, payload):
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO scans (created_at, title, text_a, text_b, score, percent, level, top_matches)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        title,
        text_a,
        text_b,
        float(score),
        int(percent),
        level,
        json.dumps(payload, ensure_ascii=False)
    ))
    conn.commit()
    scan_id = cur.lastrowid
    conn.close()
    return scan_id

def get_scan(scan_id):
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM scans WHERE id=?", (scan_id,))
    row = cur.fetchone()
    conn.close()
    return row

def list_scans(limit=None):
    conn = db_conn()
    cur = conn.cursor()
    q = "SELECT * FROM scans ORDER BY id DESC"
    if limit:
        q += " LIMIT ?"
        cur.execute(q, (limit,))
    else:
        cur.execute(q)
    rows = cur.fetchall()
    conn.close()
    return rows

def count_scans():
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS c FROM scans")
    c = cur.fetchone()["c"]
    conn.close()
    return c


# -----------------------------------------------------------------------------
# Auth helper
# -----------------------------------------------------------------------------
def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("admin_logged_in"):
            flash("Please login as admin to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


# -----------------------------------------------------------------------------
# File helpers (PDF/DOCX/TXT)
# -----------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    ext = os.path.splitext(filename.lower())[1]
    return ext in ALLOWED_EXT

def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text_from_pdf(path: str) -> str:
    # Works for text-based PDFs (not scanned images)
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)

def extract_text_from_docx(path: str) -> str:
    d = docx.Document(path)
    return "\n".join([p.text for p in d.paragraphs])

def extract_text_from_file(path: str) -> str:
    ext = os.path.splitext(path.lower())[1]
    if ext == ".txt":
        return extract_text_from_txt(path)
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext == ".docx":
        return extract_text_from_docx(path)
    return ""


# -----------------------------------------------------------------------------
# NLP / Plagiarism Detection
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s\.,;:!?'\-]", "", text)
    return text

def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]

def classify_level(score: float) -> str:
    if score >= THRESHOLDS["CRITICAL"]:
        return "CRITICAL"
    if score >= THRESHOLDS["HIGH"]:
        return "HIGH"
    if score >= THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"

def plagiarism_score(text_a: str, text_b: str):
    a = clean_text(text_a)
    b = clean_text(text_b)

    if len(a) < 20 or len(b) < 20:
        return 0.0, 0, "LOW", []

    vect = TfidfVectorizer(ngram_range=(1, 3), stop_words="english")
    tfidf = vect.fit_transform([a, b])
    score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
    percent = int(round(score * 100))
    level = classify_level(score)

    sents_a = split_sentences(a)
    sents_b = split_sentences(b)

    top_matches = []
    if sents_a and sents_b:
        vect2 = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vect2.fit_transform(sents_a + sents_b)
        mat_a = mat[:len(sents_a)]
        mat_b = mat[len(sents_a):]
        sim = cosine_similarity(mat_a, mat_b)

        pairs = []
        for i in range(sim.shape[0]):
            j = int(sim[i].argmax())
            pairs.append((float(sim[i][j]), sents_a[i], sents_b[j]))

        pairs.sort(key=lambda x: x[0], reverse=True)
        for s, sa, sb in pairs[:6]:
            if s >= 0.35:
                top_matches.append({
                    "score": round(s, 3),
                    "a": sa[:260],
                    "b": sb[:260]
                })

    return score, percent, level, top_matches


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html", title=APP_TITLE)

@app.route("/about")
def about():
    return render_template("about.html", title=APP_TITLE)

@app.route("/services")
def services():
    return render_template("services.html", title=APP_TITLE)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        user = validate_admin(email, password)
        if not user:
            flash("Invalid email or password", "danger")
            return redirect(url_for("login"))

        session["admin_logged_in"] = True
        session["admin_email"] = email
        flash("Login success ✅", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html", title=APP_TITLE)

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("home"))

@app.route("/dashboard")
@login_required
def dashboard():
    total = count_scans()
    recent = list_scans(limit=10)
    src_count = len(list_sources(limit=1000000))
    return render_template("dashboard.html", title=APP_TITLE, total=total, recent=recent, src_count=src_count)

@app.route("/sources", methods=["GET", "POST"])
@login_required
def sources():
    if request.method == "POST":
        files = request.files.getlist("sources")
        if not files or (len(files) == 1 and files[0].filename == ""):
            flash("Please select one or more files.", "warning")
            return redirect(url_for("sources"))

        saved = 0
        for f in files:
            if not f.filename:
                continue
            filename = secure_filename(f.filename)
            if not allowed_file(filename):
                flash(f"Skipped (not allowed): {filename}", "warning")
                continue

            save_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{int(datetime.utcnow().timestamp())}_{filename}")
            f.save(save_path)

            extracted = (extract_text_from_file(save_path) or "").strip()
            if len(extracted) < 30:
                flash(f"Could not extract enough text from: {filename} (maybe scanned PDF).", "warning")
                continue

            insert_source(filename, save_path, extracted)
            saved += 1

        flash(f"Uploaded {saved} source file(s) successfully ✅", "success")
        return redirect(url_for("sources"))

    srcs = list_sources(limit=200)
    return render_template("sources.html", title=APP_TITLE, sources=srcs)

@app.route("/check", methods=["GET", "POST"])
@login_required
def check():
    if request.method == "POST":
        title = (request.form.get("title") or "Untitled Scan").strip()[:150]

        typed_original = (request.form.get("original_text") or "").strip()
        original_file = request.files.get("original_file")

        original_text = ""
        if typed_original:
            original_text = typed_original
        elif original_file and original_file.filename:
            filename = secure_filename(original_file.filename)
            if not allowed_file(filename):
                flash("Original file type not allowed. Use PDF/TXT/DOCX.", "danger")
                return redirect(url_for("check"))

            path = os.path.join(app.config["UPLOAD_FOLDER"], f"ORIG_{int(datetime.utcnow().timestamp())}_{filename}")
            original_file.save(path)
            original_text = (extract_text_from_file(path) or "").strip()

        if len(original_text) < 30:
            flash("Please type/paste original text OR upload a readable original file.", "warning")
            return redirect(url_for("check"))

        srcs = list_sources(limit=500)
        if not srcs:
            flash("Upload at least 1 source document first (Sources page).", "warning")
            return redirect(url_for("sources"))

        results = []
        best = {"percent": -1, "filename": "N/A", "level": "LOW", "score": 0.0, "matches": []}

        for s in srcs:
            score, percent, level, matches = plagiarism_score(original_text, s["extracted_text"])
            item = {
                "source_id": int(s["id"]),
                "filename": s["filename"],
                "percent": int(percent),
                "level": level,
                "score": float(score),
                "matches": matches
            }
            results.append(item)
            if item["percent"] > best["percent"]:
                best = item

        results.sort(key=lambda x: x["percent"], reverse=True)

        scan_id = insert_scan(
            title=title,
            text_a=original_text,
            text_b=f"Compared with {len(results)} sources. Best: {best['filename']}",
            score=best["score"],
            percent=best["percent"],
            level=best["level"],
            payload={"best": best, "all": results[:30]}  # store top 30
        )

        return redirect(url_for("result_multi", scan_id=scan_id))

    return render_template("check_multi.html", title=APP_TITLE)

@app.route("/result-multi/<int:scan_id>")
@login_required
def result_multi(scan_id):
    scan = get_scan(scan_id)
    if not scan:
        abort(404)

    payload = {}
    try:
        payload = json.loads(scan["top_matches"] or "{}")
    except Exception:
        payload = {}

    best = payload.get("best", {})
    all_results = payload.get("all", [])
    is_high_alert = scan["level"] in ("HIGH", "CRITICAL")

    return render_template(
        "result_multi.html",
        title=APP_TITLE,
        scan=scan,
        best=best,
        results=all_results,
        is_high_alert=is_high_alert
    )

@app.route("/history")
@login_required
def history():
    scans = list_scans()
    return render_template("history.html", title=APP_TITLE, scans=scans)

@app.errorhandler(404)
def not_found(e):
    return render_template("404.html", title=APP_TITLE), 404


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
