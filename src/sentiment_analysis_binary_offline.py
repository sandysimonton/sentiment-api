from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# Point to the cached snapshot directory
MODEL_PATH = "/Users/sandy/.cache/huggingface/hub/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english/snapshots/714eb0fa89d2f80546fda750413ed43d93601a13"

# Load model and tokenizer from local
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Can load from either .safetensors or .bin
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# Load sentiment analysis pipeline
analyzer = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# Take input and process
text = input("Enter a sentence to analyze sentiment: ")
result = analyzer(text)[0]
print(f"Label: {result['label']}, Confidence: {result['score']:.2f}")