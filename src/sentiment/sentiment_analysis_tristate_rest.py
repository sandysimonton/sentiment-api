from flask import Flask, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# Load same old sentiment model once at startup
analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

@app.route("/analyze", methods=["POST"])
def analyze():
    # Fire a request just from curl for now:
    # curl -X POST http://127.0.0.1:5000/analyze -H "Content-Type: application/json" -d "{\"text\": \"This ui is so intuitive!\"}"
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "No 'text' in request"}), 400

    text = data["text"]
    result = analyzer(text)[0]

    return jsonify({
        "label": result["label"].capitalize(),
        "confidence": round(result["score"], 4)
    })

if __name__ == "__main__":
    app.run(port=5000)# Runs on http://127.0.0.1:5000
    #JSON Response: {"confidence":0.9843,"label":"Positive"}
