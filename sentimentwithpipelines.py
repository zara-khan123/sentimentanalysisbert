from transformers import pipeline

feedback = [
"The AI concepts were explained very clealy but the pace was fast",
"The instructors was excellent but the assignments were too difficult",
"Good content, poor practical examples",
"The course structure was confusing and stressful"
]


sentiment_ai = pipeline(
	"sentiment-analysis",
     model="distilbert-base-uncased-finetuned-sst-2-english")

results = []

for text in feedback:
	output = sentiment_ai(text)[0]
    results.append({
    "text": text,
    "sentiment" : output["label"],
    "confidence": round(output["score"], 3)
    })

print("\n---SENTIMENT ANALYSIS RESULTS ---")
for r in results:
	print(r)

keyword_ai = pipeline(
	"token-classification",
     model="dslim/bert-base-NER",
     aggregation_strategy="simple"
     )

print("\n---KEYWORDS IDENTIFIED BY AI---")
for text in feedback:
	print("\nFeedback:", text)
	keywords = keyword_ai(text)
    for k in keywords:
        print("Keyword:", k["word"], "| Type:", k["entity group"])
 

negative_issues = []

for r in results:
	if r["sentiment"] == "NEGATIVE":
    negative_issues.append(r["text"])

print("\n--- AI IDENTIFIED PROBLEMATIC FEEDBACK ---")
for issue in negative_issues:
print("-", issue)