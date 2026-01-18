import streamlit as st
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from nltk.corpus import stopwords
import nltk

# ------------------ NLTK SETUP ------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ------------------ TEXT EXTRACTION ------------------

def extract_pdf_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def extract_docx_text(file):
    doc = Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

# ------------------ PREPROCESSING ------------------

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ------------------ JD KEYWORD EXTRACTION ------------------

GENERIC_WORDS = {
    "experience", "knowledge", "skills", "responsibilities",
    "required", "role", "position", "team", "work",
    "ability", "looking", "candidate", "job",
    "strong", "good", "excellent", "including"
}

def extract_important_terms(text, top_n=25):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform([text])
    scores = tfidf.toarray()[0]
    terms = vectorizer.get_feature_names_out()

    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    keywords = [
        term for term, score in ranked
        if term not in GENERIC_WORDS and len(term) > 2
    ]
    return keywords[:top_n]

# ------------------ FEEDBACK GENERATION ------------------

def generate_feedback(jd_terms, resume_text):
    resume_words = set(resume_text.split())
    missing = [term for term in jd_terms if term not in resume_words]

    suggestions = []
    for term in missing[:10]:
        suggestions.append(
            f"Consider adding or strengthening experience related to **{term}**."
        )
    return suggestions

# ------------------ STREAMLIT UI ------------------

st.set_page_config(page_title="Universal Resume Matcher", layout="centered")
st.title("📄 Universal Resume–Job Matcher")
st.write("Upload your resume and job description to see how well they match and what you can improve.")

resume_file = st.file_uploader("Upload Resume (PDF / DOCX)", type=["pdf", "docx"])
jd_file = st.file_uploader("Upload Job Description (PDF / DOCX)", type=["pdf", "docx"])

if resume_file and jd_file:

    # Extract resume
    if resume_file.name.endswith(".pdf"):
        resume_text = extract_pdf_text(resume_file)
    else:
        resume_text = extract_docx_text(resume_file)

    # Extract JD
    if jd_file.name.endswith(".pdf"):
        jd_text = extract_pdf_text(jd_file)
    else:
        jd_text = extract_docx_text(jd_file)

    # Preprocess
    resume_clean = preprocess(resume_text)
    jd_clean = preprocess(jd_text)

    # ------------------ MATCH SCORE ------------------
    vectorizer = TfidfVectorizer()
    tfidf_vectors = vectorizer.fit_transform([resume_clean, jd_clean])
    score = cosine_similarity(tfidf_vectors[0], tfidf_vectors[1])[0][0]

    st.success(f"✅ Resume Match Score: {score*100:.2f}%")

    # ------------------ IMPROVEMENT FEEDBACK ------------------
    jd_terms = extract_important_terms(jd_clean)
    feedback = generate_feedback(jd_terms, resume_clean)

    st.subheader("📌 What You Need to Improve")

    if feedback:
        for tip in feedback:
            st.warning(tip)
    else:
        st.success("Your resume aligns very well with this job description!")

