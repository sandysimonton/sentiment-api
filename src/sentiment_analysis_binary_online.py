from transformers import pipeline

# Load sentiment analysis pipeline from http request
analyzer = pipeline("sentiment-analysis")

# Get simple text input from user using "input"
text = input("Enter a sentence to analyze sentiment: ")

# Analyze and print result, then exit
result = analyzer(text)[0]
print(f"Label: {result['label']}, Confidence: {result['score']:.2f}")
