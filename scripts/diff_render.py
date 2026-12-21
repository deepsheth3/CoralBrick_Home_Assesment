"""Summarize differences between two rendered prompts. Usage: diff_render.py <a.txt> <b.txt>"""
import difflib, sys
a, b = open(sys.argv[1]).read(), open(sys.argv[2]).read()
print(f"chars: a={len(a)} b={len(b)}")
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
print(f"{len(ops)} differing regions; largest by size:")
for tag, i1, i2, j1, j2 in sorted(ops, key=lambda o: -max(o[2] - o[1], o[4] - o[3]))[:6]:
    print(f"--- {tag} a[{i1}:{i2}] ({i2-i1} chars) -> b[{j1}:{j2}] ({j2-j1} chars)")
    print("  a:", repr(a[max(0, i1 - 80):i2 + 80][:400]))
    print("  b:", repr(b[max(0, j1 - 80):j2 + 80][:400]))
