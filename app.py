import os
import io
import re
import tempfile
from typing import List, Tuple, Optional, Dict

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# Optional NLP with spaCy
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = None
except Exception:
    nlp = None

# Optional OpenAI rewording
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# PDF parsing
try:
    from pdfminer.high_level import extract_text as pdf_extract_text
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False

# DOCX parsing
try:
    import docx2txt
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    # keep words with alphabets and numbers
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-+/.]*", text)
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]


def spacy_tokenize(text: str) -> List[str]:
    if not nlp:
        return simple_tokenize(text)
    doc = nlp(text)
    tokens = []
    for tok in doc:
        if tok.is_stop or tok.is_punct or tok.is_space:
            continue
        lemma = tok.lemma_.lower().strip()
        if lemma and re.search(r"[a-zA-Z]", lemma):
            tokens.append(lemma)
    return tokens


def parse_pdf(upload) -> str:
    if not PDF_AVAILABLE:
        return ""
    try:
        # pdfminer supports file-like objects
        data = upload.read()
        buf = io.BytesIO(data)
        text = pdf_extract_text(buf) or ""
        return normalize_text(text)
    except Exception:
        return ""


def parse_docx(upload) -> str:
    if not DOCX_AVAILABLE:
        return ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(upload.read())
            tmp.flush()
            path = tmp.name
        text = docx2txt.process(path) or ""
        try:
            os.unlink(path)
        except Exception:
            pass
        return normalize_text(text)
    except Exception:
        return ""


def parse_txt(upload) -> str:
    try:
        raw = upload.read()
        try:
            text = raw.decode("utf-8", errors="ignore")
        except Exception:
            text = raw.decode("latin-1", errors="ignore")
        return normalize_text(text)
    except Exception:
        return ""


def parse_resume(upload) -> Tuple[str, List[str]]:
    """
    Returns (text, warnings)
    """
    warnings = []
    if upload is None:
        return "", ["No file uploaded."]

    name = upload.name.lower()
    text = ""
    if name.endswith(".pdf"):
        if not PDF_AVAILABLE:
            warnings.append("pdfminer.six not installed; cannot parse PDF.")
        else:
            text = parse_pdf(upload)
    elif name.endswith(".docx"):
        if not DOCX_AVAILABLE:
            warnings.append("docx2txt not installed; cannot parse DOCX.")
        else:
            text = parse_docx(upload)
    elif name.endswith(".txt"):
        text = parse_txt(upload)
    else:
        # Try by mime
        mime = getattr(upload, "type", "")
        if "pdf" in mime and PDF_AVAILABLE:
            text = parse_pdf(upload)
        elif "word" in mime and DOCX_AVAILABLE:
            text = parse_docx(upload)
        else:
            warnings.append("Unsupported file type. Please upload PDF, DOCX, or TXT.")

    if not text:
        warnings.append("Resume text could not be extracted or is empty.")

    return text, warnings


def build_vectorizer(use_spacy: bool = True) -> TfidfVectorizer:
    tokenizer = spacy_tokenize if (use_spacy and nlp) else simple_tokenize
    vectorizer = TfidfVectorizer(tokenizer=tokenizer, ngram_range=(1, 2), min_df=1, max_df=0.95)
    return vectorizer


def compute_match_score(resume_text: str, jd_text: str) -> Tuple[float, Optional[TfidfVectorizer]]:
    if not resume_text or not jd_text:
        return 0.0, None
    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform([jd_text, resume_text])
    sim = cosine_similarity(X[0:1], X[1:2])[0][0]
    return float(sim), vectorizer


def extract_keywords_spacy(text: str, top_k: int = 25) -> List[str]:
    if not nlp:
        return []
    doc = nlp(text)
    # collect noun_chunks and proper nouns
    chunks = set()
    for chunk in doc.noun_chunks:
        s = chunk.text.strip()
        if len(s) > 2 and not all(ch.isspace() for ch in s):
            chunks.add(s)
    proper = set()
    for tok in doc:
        if tok.pos_ in {"PROPN", "NOUN"} and not tok.is_stop and tok.is_alpha:
            proper.add(tok.lemma_)
    candidates = list(chunks | proper)
    # simple scoring by length and frequency
    scores = {}
    low = text.lower()
    for c in candidates:
        c_l = c.lower()
        freq = low.count(c_l)
        scores[c] = freq * 2 + len(c.split())
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [k for k, _ in ranked[:top_k]]


def extract_keywords_fallback(text: str, top_k: int = 25) -> List[str]:
    tokens = simple_tokenize(text)
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [k for k, _ in ranked[:top_k]]


def extract_jd_keywords(text: str, top_k: int = 25) -> List[str]:
    kws = extract_keywords_spacy(text, top_k)
    if not kws:
        kws = extract_keywords_fallback(text, top_k)
    # Deduplicate while preserving order (case-insensitive)
    seen = set()
    result = []
    for k in kws:
        kl = k.lower()
        if kl not in seen:
            result.append(k)
            seen.add(kl)
    return result


def find_missing_keywords(resume_text: str, jd_keywords: List[str]) -> Tuple[List[str], List[str]]:
    in_resume = []
    missing = []
    low = resume_text.lower()
    for kw in jd_keywords:
        if kw.lower() in low:
            in_resume.append(kw)
        else:
            missing.append(kw)
    return in_resume, missing


def openai_rewrite(bullet: str, jd_text: str) -> Optional[str]:
    if not OPENAI_AVAILABLE:
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        client = OpenAI()
        # Model name can be adjusted by the user via sidebar
        model = st.session_state.get("openai_model", "gpt-4o-mini")
        prompt = (
            "You are a resume writing assistant. Given a resume bullet and a job description, "
            "rewrite the bullet to better match the job description while remaining truthful and concise. "
            "Return a single improved bullet, 1-2 lines, starting with a strong action verb.\n\n"
            f"Job Description:\n{jd_text}\n\n"
            f"Resume Bullet:\n{bullet}\n\nImproved Bullet:"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You improve resume bullets with relevant keywords while staying accurate."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=180,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None


# Streamlit UI
st.set_page_config(page_title="AI-Powered Resume Analyzer", page_icon="🧠", layout="wide")

st.title("🧠 AI-Powered Resume Analyzer")

with st.sidebar:
    st.header("Settings")
    st.caption("NLP settings")
    use_spacy = st.checkbox("Use spaCy lemmatization (if available)", value=True)
    st.session_state["use_spacy"] = use_spacy
    st.caption("Rewording (optional)")
    if OPENAI_AVAILABLE:
        st.session_state["openai_model"] = st.selectbox(
            "OpenAI model",
            options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
            index=0,
        )
        if os.getenv("OPENAI_API_KEY"):
            st.success("OPENAI_API_KEY detected. Rewording enabled.")
        else:
            st.info("Set OPENAI_API_KEY in your environment to enable rewording.")
    else:
        st.info("openai package not installed. Install to enable rewording.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1) Upload Resume (PDF/DOCX/TXT)")
    upload = st.file_uploader("Choose your resume file", type=["pdf", "docx", "txt"], accept_multiple_files=False)
    resume_text = ""
    resume_warnings: List[str] = []
    if upload is not None:
        resume_text, resume_warnings = parse_resume(upload)
        if resume_warnings:
            for w in resume_warnings:
                st.warning(w)
        if resume_text:
            st.success(f"Extracted {len(resume_text)} characters from resume.")
            with st.expander("Preview extracted resume text"):
                st.text_area("Resume Text", value=resume_text, height=240)

with col2:
    st.subheader("2) Paste Job Description")
    jd_text = st.text_area("Job Description", height=320, placeholder="Paste the target JD here…")

st.divider()

analyze = st.button("Analyze Match")

if analyze:
    if not resume_text or not jd_text:
        st.error("Please provide both a resume and a job description.")
    else:
        # Compute similarity
        vectorizer = build_vectorizer(use_spacy=st.session_state.get("use_spacy", True))
        X = vectorizer.fit_transform([jd_text, resume_text])
        sim = cosine_similarity(X[0:1], X[1:2])[0][0]
        score_pct = round(sim * 100, 2)

        st.subheader("Match Score")
        st.metric("Similarity", f"{score_pct}%")

        # Keywords
        st.subheader("Keyword Coverage")
        jd_keywords = extract_jd_keywords(jd_text, top_k=25)
        present, missing = find_missing_keywords(resume_text, jd_keywords)

        colk1, colk2 = st.columns(2)
        with colk1:
            st.write("Present in Resume")
            if present:
                st.success(", ".join(present))
            else:
                st.info("No JD keywords detected in resume.")
        with colk2:
            st.write("Missing / Consider Adding")
            if missing:
                st.warning(", ".join(missing))
            else:
                st.success("Great! You seem to cover top JD keywords.")

        # Suggestions
        st.subheader("Suggestions")
        suggestions = []
        if score_pct < 50:
            suggestions.append("Tailor your summary to mirror the JD's core skills and responsibilities.")
        if missing:
            suggestions.append("Incorporate missing keywords where truthful, ideally in bullet points with measurable results.")
        if len(resume_text) > 15000:
            suggestions.append("Your resume seems long; consider trimming to 1-2 pages for focus.")
        if suggestions:
            for s in suggestions:
                st.write("- " + s)
        else:
            st.write("You're in great shape. Minor refinements only.")

        st.subheader("Optional: Improve a Resume Bullet")
        st.caption("Paste one bullet and get a JD-aligned rewrite (uses OpenAI if configured; otherwise heuristic).")
        bullet = st.text_area("Your bullet", height=120, placeholder="E.g., Led backend development for X…")
        if st.button("Rewrite Bullet"):
            improved = openai_rewrite(bullet, jd_text)
            if not improved:
                # Heuristic fallback: add top missing keyword and action/result framing
                focus_kw = (missing[0] if missing else (present[0] if present else "impact"))
                improved = (
                    f"Delivered {focus_kw}-focused outcomes by {bullet.strip().rstrip('.')} — "
                    f"quantified results where possible (%, $, time), and aligned to JD priorities."
                )
            st.text_area("Improved Bullet", value=improved, height=120)

st.divider()

st.caption(
    "Disclaimer: Use suggestions responsibly. Only include skills and experiences you truly possess."
)

