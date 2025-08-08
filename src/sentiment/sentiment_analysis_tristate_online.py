from transformers import pipeline

# Load sentiment analysis pipeline from http request
analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

while True:
    # Get simple text input from user using "input"
    text = input("Enter a sentence to analyze sentiment: ")
    if text == "q": break

    # Analyze and print result, then exit
    result = analyzer(text)[0]

    print(f"Label: {result['label'].capitalize()}, Confidence: {result['score']:.2f}")


