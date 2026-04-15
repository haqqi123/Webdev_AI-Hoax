import requests

url = "http://127.0.0.1:8000/predict"
data = {"text": "Presiden meresmikan bandara baru di Kalimantan hari ini."}

print("Testing prediction...")
try:
    # We need to run the server first, but we can also test the logic by importing it
    from main import model, vectorizer, LABEL_MAP
    import numpy as np

    if model and vectorizer:
        text = data["text"]
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        print(f"Text: {text}")
        print(f"Label: {LABEL_MAP[pred]}")
        print(f"Confidence: {prob[pred]:.4f}")
        print("Logic Verification: SUCCESS")
    else:
        print("Logic Verification: FAILED (Model or Vectorizer not loaded)")

except Exception as e:
    print(f"Error during verification: {e}")
