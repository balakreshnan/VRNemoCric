from pathlib import Path
p = Path(__file__).parent / "template.html"; s = p.read_text(encoding="utf-8")
a = s.index(" ['Cut-off rate',"); b = s.index("\n", a) + 1
s = s[:a] + s[b:]
x = "vb===0&&vt===0?' Both are zero here, so there are no bars to draw: every one of the 2,400 episodes of each model finished.':"
assert s.count(x) == 1; s = s.replace(x, "")
p.write_text(s, encoding="utf-8", newline="\n"); print("ok")
