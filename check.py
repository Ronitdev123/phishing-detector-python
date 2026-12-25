from phishing_detector import build_model, classify, demo_data

print("Model taiyaar ho raha hai...")
df = demo_data()
model = build_model().fit(df[["text"]], df["label"])
print("Note: ye demo model hai, iske result par pura bharosa mat karo.")

while True:
    text = input("\nEmail ek line mein paste karo (band karne ke liye q): ").strip()
    if text.lower() == "q":
        break
    if text:
        label, score = classify(model, text)
        print(f"Result: {label} (phishing score {score:.2f})")
