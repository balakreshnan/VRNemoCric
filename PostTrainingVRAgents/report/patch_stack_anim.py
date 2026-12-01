"""One-off edit of report/template.html: rows of the stack table animate in when the table scrolls into view or is filtered."""
from pathlib import Path
p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
rep(".badge.nv{", "@keyframes rowin{from{opacity:0;transform:translateX(-14px)}to{opacity:1;transform:none}}@keyframes pop{0%{transform:scale(.6);opacity:0}70%{transform:scale(1.12)}100%{transform:scale(1);opacity:1}}\n#t_stack tr.rin{opacity:0;animation:rowin .45s ease-out forwards}#t_stack tr.rin .badge.nv{display:inline-block;animation:pop .5s ease-out backwards}\n@media (prefers-reduced-motion:reduce){#t_stack tr.rin{opacity:1;animation:none}#t_stack tr.rin .badge.nv{animation:none}}\n.badge.nv{")
rep("${rows.map((r,i)=>`<tr><td>${i===0||rows[i-1][0]!==r[0]?r[0]:''}</td>", "${rows.map((r,i)=>`<tr class=\"rin\" style=\"animation-delay:${i*55}ms\"><td>${i===0||rows[i-1][0]!==r[0]?r[0]:''}</td>")
rep("${r[2]?' <span class=\"badge nv\">NVIDIA</span>':''}", "${r[2]?` <span class=\"badge nv\" style=\"animation-delay:${i*55+250}ms\">NVIDIA</span>`:''}")
# play the entrance when the table first scrolls into view (and again whenever the filter changes)
rep("function renderAll(){tiles();cmp();flow();stack();", "function renderAll(){tiles();cmp();flow();stack();if(!renderAll.io&&'IntersectionObserver' in window){renderAll.io=new IntersectionObserver(e=>{if(e.some(x=>x.isIntersecting)){stack();renderAll.io.disconnect()}},{threshold:.15});renderAll.io.observe($('t_stack'))}")
p.write_text(s, encoding="utf-8")
print("patched")
