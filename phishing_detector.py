"""Phishing email detector.

  python phishing_detector.py                      # demo on built-in synthetic data
  python phishing_detector.py --data emails.csv    # CSV columns: text,label (1=phishing, 0=safe)
  python phishing_detector.py --predict "text..."  # also classify one email
"""
import argparse, random, re
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
URGENT = ["urgent", "immediately", "suspended", "verify", "expire", "locked",
          "within 24 hours", "final warning", "unusual activity"]
SENSITIVE = ["password", "login", "account", "credit card", "bank", "ssn",
             "gift card", "prize", "winner", "refund"]
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly"}
BAD_TLDS = (".xyz", ".top", ".tk", ".ru", ".click", ".info", ".zip")


def email_features(text):
    low = text.lower()
    urls = [u.rstrip(".,;:!?") for u in URL_RE.findall(text)]
    parsed = [urlparse(u if "://" in u else "http://" + u) for u in urls]
    hosts = []
    for p in parsed:
        try:
            hosts.append(p.hostname or "")
        except ValueError:          # malformed URL
            hosts.append("")
    return [
        len(urls),
        sum(p.scheme == "http" for p in parsed),
        sum(bool(re.fullmatch(r"[\d.]+", h)) for h in hosts),   # raw IP
        sum(h in SHORTENERS for h in hosts),
        sum(h.endswith(BAD_TLDS) for h in hosts),
        sum("@" in p.netloc for p in parsed),
        max((h.count(".") for h in hosts), default=0),
        max((h.count("-") for h in hosts), default=0),
        max((len(u) for u in urls), default=0),
        sum(k in low for k in URGENT),
        sum(k in low for k in SENSITIVE),
        text.count("!"),
        sum(c.isupper() for c in text) / max(len(text), 1),
    ]


def numeric_features(texts):
    return np.array([email_features(t) for t in texts], dtype=float)


def build_model():
    features = ColumnTransformer([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  sublinear_tf=True, max_features=20000), "text"),
        ("meta", Pipeline([
            ("extract", FunctionTransformer(numeric_features)),
            ("scale", MaxAbsScaler())]), "text"),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(C=4, max_iter=2000,
                                                class_weight="balanced"))])


def demo_data(n_per_template=30, seed=42):
    """Synthetic emails. For testing the code only, not for real-world use."""
    phishing = [
        "URGENT: your {s} account is suspended. Verify your password at http://{s}-secure.verify-login.xyz/a{n}",
        "Congratulations! You are a winner of a ${n} prize. Claim now: http://bit.ly/{n}win",
        "Unusual activity on your bank account. Login immediately: http://192.168.{d}.{d}/bank",
        "Your mailbox will expire within 24 hours. Keep your password here: http://mail.{s}.support-{n}.top/keep",
        "You have a tax refund of ${n}. Submit your credit card details at http://refund-portal{n}.info/form",
        "Hi, are you free? I need you to buy gift cards immediately and send me the codes. Keep this private.",
        "Final warning! Package held. Pay the fee at http://{s}.com@track-{n}.click/pay",
        "Someone shared a document with you. Sign in with your password to view: http://docs-{s}.ru/view?id={n}",
    ]
    safe = [
        "Hi {p}, the meeting moved to {d} pm. Agenda is here: https://docs.google.com/document/d/{n}",
        "Your order {n} has shipped. Track it at https://www.amazon.com/orders/{n}",
        "{p}, can you review the pull request when you get a chance? https://github.com/team/app/pull/{n}",
        "Thanks for lunch yesterday, {p}. Let's do it again next week.",
        "Your monthly bank statement is ready. Sign in through the app as usual to view it.",
        "Reminder: dentist appointment on the {d}th. Reply to reschedule.",
        "You requested a password reset. If this was you, use https://github.com/password_reset/{n}",
        "Newsletter: {d} new articles this week at https://www.nytimes.com/section/technology",
    ]
    rng, rows = random.Random(seed), []
    for label, templates in ((1, phishing), (0, safe)):
        for i, t in enumerate(templates):
            for _ in range(n_per_template):
                text = t.format(s=rng.choice(["paypal", "apple", "netflix", "office"]),
                                p=rng.choice(["Sam", "Priya", "Alex", "Maria"]),
                                n=rng.randint(100, 99999), d=rng.randint(2, 28))
                rows.append((text, label, f"{label}-{i}"))
    return pd.DataFrame(rows, columns=["text", "label", "group"])


def classify(model, text):
    p = model.predict_proba(pd.DataFrame({"text": [text]}))[0, 1]
    return ("Phishing" if p >= 0.5 else "Safe"), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV with text,label columns")
    ap.add_argument("--predict", help="email text to classify")
    args = ap.parse_args()

    if args.data:
        df = pd.read_csv(args.data).dropna(subset=["text", "label"])
        df = df.drop_duplicates("text")
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(int)
        train, test = train_test_split(df, test_size=0.2, stratify=df["label"],
                                       random_state=42)
    else:
        print("Using SYNTHETIC demo data. Scores do not reflect real-world accuracy.")
        df = demo_data()
        # Hold out whole templates so test emails are unlike the training ones
        parts = []
        for label in (0, 1):
            d = df[df.label == label]
            split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=1)
            tr, te = next(split.split(d, groups=d.group))
            parts.append((d.iloc[tr], d.iloc[te]))
        train = pd.concat([p[0] for p in parts])
        test = pd.concat([p[1] for p in parts])

    model = build_model().fit(train[["text"]], train["label"])
    pred = model.predict(test[["text"]])
    cm = confusion_matrix(test["label"], pred, labels=[0, 1])

    print(f"\nAccuracy: {accuracy_score(test['label'], pred):.2%}")
    print("Confusion matrix (rows=actual, cols=predicted) [Safe, Phishing]:")
    print(cm)
    print(classification_report(test["label"], pred, labels=[0, 1],
                                target_names=["Safe", "Phishing"], zero_division=0))

    ConfusionMatrixDisplay(cm, display_labels=["Safe", "Phishing"]).plot(cmap="Blues")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    joblib.dump(model, "phishing_model.joblib")

    samples = [args.predict] if args.predict else [
        "Your account is locked. Verify now: http://secure-login.example.xyz/verify",
        "Hey, attached are the notes from today's class. See you Thursday.",
    ]
    for s in samples:
        label, p = classify(model, s)
        print(f"{label:8} (phishing score {p:.2f}): {s[:70]}")


if __name__ == "__main__":
    main()
