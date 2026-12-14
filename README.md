# Phishing & Malicious URL Classifier

An end-to-end URL classification service that detects **benign**, **defacement**, **malware**, and **phishing** URLs using lexical feature extraction and a scikit-learn `RandomForestClassifier` pipeline, served via **FastAPI**, **Gradio**, and **Docker**.

---

## Project Structure

```text
phishing-api/
├── app/
│   ├── __init__.py
│   ├── features.py          # URL normalization & lexical feature extraction
│   ├── gradio_app.py        # Interactive Gradio web interface
│   └── main.py              # FastAPI backend & inference routes
├── notebooks/
│   └── README.md            # Jupyter notebook walkthrough & training code
├── .dockerignore
├── .gitignore
├── .python-version          # Python 3.14
├── Dockerfile               # Container setup using uv
├── pyproject.toml
├── uv.lock
└── README.md