"""The shortest version: three questions, with no system turn and with an empty one.

    ollama pull gemma4:e4b-it-qat
    python demo.py

Needs only Python 3 and Ollama running on this computer.
"""
import json
import urllib.request

MODEL = "gemma4:e4b-it-qat"
QUESTIONS = ("In what year was Juventus FC founded?", "In what year was Nvidia founded?", "In what year was Spotify founded?")


def ask(messages):
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 1, "num_predict": 60, "num_ctx": 2048}}
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return " ".join(json.load(reply)["message"]["content"].split())


if __name__ == "__main__":
    for question in QUESTIONS:
        user = {"role": "user", "content": question}
        print(question)
        print("   no system turn:   ", ask([user]))
        print("   empty system turn:", ask([{"role": "system", "content": ""}, user]))
