"""A tiny, intentionally memorized code corpus with reversible tokenization."""

import re

PROMPT = "Write a python function to merge two sorted lists"
QUESTIONS = {"ascending": PROMPT, "descending": PROMPT + " in descending order"}
SOURCE = """def merge(left, right):
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return result + left[i:] + right[j:]
"""


def split(text):
    return re.findall(r"\w+| +|\n|<=|>=|\+=|[^\w\s]", text)


def corpus():
    rows = {}
    for case, question in QUESTIONS.items():
        answer = SOURCE if case == "ascending" else SOURCE.replace("<=", ">=")
        rows[case] = split(question) + ["<reply>"] + split(answer) + ["<end>"]
    return rows


WORDS = sorted(set().union(*corpus().values()))
INDEX = {word: i for i, word in enumerate(WORDS)}
END = INDEX["<end>"]


def ids(words):
    return [INDEX[word] for word in words]


def prompt(case):
    return ids(split(QUESTIONS[case]) + ["<reply>"])


def text(tokens):
    return "".join(WORDS[token] for token in tokens if token != END)
