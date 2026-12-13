import gradio as gr
import requests

API_URL = "http://localhost:8000/predict"


def check_url(url: str):
    if not url or not url.strip():
        return "Please enter a URL.", {}
    r = requests.post(API_URL, json={"url": url}, timeout=10)
    r.raise_for_status()
    data = r.json()
    return data["prediction"], data["probabilities"]


demo = gr.Interface(
    fn=check_url,
    inputs=gr.Textbox(label="URL", placeholder="https://example.com/page"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Label(label="Probabilities"),
    ],
    title="Malicious URL Classifier",
    description="Classifies a URL as benign, defacement, malware or phishing. "
                "Accuracy is about 0.85, and phishing detection is weak.",
    examples=[
        ["https://www.google.com"],
        ["http://192.168.1.5/login.php"],
    ],
)

if __name__ == "__main__":
    demo.launch()
    