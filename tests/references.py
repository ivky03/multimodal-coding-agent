"""Hand-written correct answers, used to check that the eval problems are graded fairly."""
REFERENCES = {
    "merge_intervals": '''
def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
''',
    "calculator": '''
import re
def calculate(expression):
    t = re.findall(r"\\d+|[-+*/()]", expression)
    def factor():
        x = t.pop(0)
        if x == "-":
            return -factor()
        if x == "(":
            v = expr(); t.pop(0)
            return v
        return int(x)
    def term():
        v = factor()
        while t and t[0] in "*/":
            op, w = t.pop(0), None
            w = factor()
            v = v * w if op == "*" else (abs(v) // abs(w)) * (1 if (v < 0) == (w < 0) else -1)
        return v
    def expr():
        v = term()
        while t and t[0] in "+-":
            v = v + term() if t.pop(0) == "+" else v - term()
        return v
    return expr()
''',
    "edit_distance": '''
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]
''',
    "top_words": '''
import re
from collections import Counter
def top_words(text, k):
    c = Counter(re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower()))
    return sorted(c, key=lambda w: (-c[w], w))[:k]
''',
    "course_order": '''
import heapq
def course_order(n, prerequisites):
    need, after = [0] * n, [[] for _ in range(n)]
    for a, b in prerequisites:
        need[a] += 1; after[b].append(a)
    heap, out = [i for i in range(n) if not need[i]], []
    while heap:
        x = heapq.heappop(heap); out.append(x)
        for y in after[x]:
            need[y] -= 1
            if not need[y]:
                heapq.heappush(heap, y)
    return out if len(out) == n else []
''',
    "rain_water": '''
def trap(h):
    return sum(min(max(h[:i + 1]), max(h[i:])) - x for i, x in enumerate(h))
''',
    "wildcard": '''
from functools import cache
def is_match(text, pattern):
    @cache
    def go(i, j):
        if j == len(pattern):
            return i == len(text)
        hit = i < len(text) and pattern[j] in (text[i], ".")
        if pattern[j + 1:j + 2] == "*":
            return go(i, j + 2) or (hit and go(i + 1, j))
        return hit and go(i + 1, j + 1)
    return go(0, 0)
''',
    "duration": '''
def format_duration(seconds):
    if not seconds:
        return "now"
    left, parts = abs(seconds), []
    for name, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        n, left = divmod(left, size)
        if n:
            parts.append(f"{n} {name}" + "s" * (n != 1))
    text = " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]
    return text + " ago" * (seconds < 0)
''',
}
