from pathlib import Path
p = Path(__file__).parent / "template.html"; s = p.read_text(encoding="utf-8")
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("let cmpSel=5;", "let cmpSel=0;")
rep("$('cmp_note').textContent=c[4]+(ch==null||!isFinite(ch)?'':",
    "$('cmp_note').textContent=c[4]+(vb===0&&vt===0?' Both are zero here, so there are no bars to draw: every one of the 2,400 episodes of each model finished.':ch==null||!isFinite(ch)?'':")
p.write_text(s, encoding="utf-8", newline="\n"); print("ok")
