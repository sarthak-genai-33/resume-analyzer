# AI-Powered Resume Analyzer

A Streamlit app to analyze how well a resume matches a job description.

Features:
- Upload resume (PDF/DOCX/TXT) and paste a job description
- TF-IDF cosine similarity match score
- JD keyword extraction and missing keyword suggestions
- Optional rewording of bullets using OpenAI API

## Setup

1) Create and activate a virtual environment
- macOS/Linux (bash/zsh):
  python3 -m venv .venv
  source .venv/bin/activate

- Windows (PowerShell):
  python -m venv .venv
  .venv\Scripts\Activate.ps1

2) Install dependencies
  pip install -r requirements.txt

3) (Optional) Download spaCy English model for better lemmatization
  python -m spacy download en_core_web_sm

4) (Optional) Enable OpenAI rewording
- Set your API key in the environment (do NOT put secrets in code):
  export OPENAI_API_KEY={{OPENAI_API_KEY}}

- You can choose the model in the sidebar.

## Run the app
  streamlit run app.py

Then open the URL printed by Streamlit (usually http://localhost:8501).

## Notes
- PDF parsing uses pdfminer.six and works best on text-based PDFs.
- DOC parsing is not supported; convert to PDF or DOCX first.
- Only include skills and experiences you truly possess.

