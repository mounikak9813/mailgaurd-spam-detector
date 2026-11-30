import json
import math
import string
from pathlib import Path

from django.shortcuts import render

# Load the trained model data
MODEL_PATH = Path(__file__).resolve().parent.parent / "spam_model.json"

with open(MODEL_PATH, "r", encoding="utf-8") as file:
    model_data = json.load(file)

spam_word_count = model_data["spam_word_count"]
ham_word_count = model_data["ham_word_count"]
P_spam = model_data["P_spam"]
P_ham = model_data["P_ham"]
vocab = set(model_data["vocab"])
total_spam_words = model_data["total_spam_words"]
total_ham_words = model_data["total_ham_words"]


def clean(text):
    text = text.lower()
    for ch in string.punctuation:
        text = text.replace(ch, "")
    return text.split()


def p_word_given_spam(w):
    return (spam_word_count.get(w, 0) + 1) / (
        total_spam_words + len(vocab)
    )


def p_word_given_ham(w):
    return (ham_word_count.get(w, 0) + 1) / (
        total_ham_words + len(vocab)
    )


def classify(message):
    score_spam = math.log(P_spam)
    score_ham = math.log(P_ham)

    for w in clean(message):
        if w in vocab:
            score_spam += math.log(p_word_given_spam(w))
            score_ham += math.log(p_word_given_ham(w))

    return "SPAM" if score_spam > score_ham else "NOT SPAM (HAM)"


def home(request):
    result = ""

    if request.method == "POST":
        message = request.POST.get("message", "")
        if message.strip():
            result = classify(message)

    return render(request, "detector/index.html", {"result": result})