"""Prototipo de parser robusto (solo stdlib) para comunicados y actas del FOMC."""
import re, sys
from html.parser import HTMLParser
from pathlib import Path

BLOCK = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "div", "td", "tr", "table", "ul", "ol"}
SKIP = {"script", "style", "ul", "ol", "table", "noscript"}
VOID = {"br", "img", "meta", "link", "input", "hr"}

def fix_mojibake(t):
    try:
        return t.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return t

class _Article(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0          # profundidad de div dentro de #article (0 = fuera)
        self.skip = 0           # dentro de ul/script/table o del div.heading
        self.skip_div_depths = []
        self.blocks = []        # (kind, text) kind: 'p' | 'h'
        self.buf = []
        self.cur_kind = "p"
        self.cur_skip_p = False
        self.strong_only = True
        self.in_strong = 0
    def _flush(self):
        txt = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if txt and not self.cur_skip_p:
            self.blocks.append((self.cur_kind, txt))
        self.buf = []; self.cur_kind = "p"; self.cur_skip_p = False
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.depth == 0:
            if tag == "div" and a.get("id") == "article":
                self.depth = 1
            return
        if tag in VOID:
            if tag == "br": 
                self.buf.append(" \n ")
            return
        if tag == "div":
            self._flush()
            self.depth += 1
            cls = a.get("class") or ""
            if "heading" in cls.split():
                self.skip_div_depths.append(self.depth); self.skip += 1
            return
        if tag in SKIP:
            self._flush(); self.skip += 1; return
        if tag in BLOCK:
            self._flush()
            self.cur_kind = "h" if tag.startswith("h") else "p"
            cls = a.get("class") or ""
            self.cur_skip_p = any(c in cls for c in ("releaseTime", "article__time"))
    def handle_endtag(self, tag):
        if self.depth == 0: return
        if tag == "div":
            self._flush()
            if self.skip_div_depths and self.skip_div_depths[-1] == self.depth:
                self.skip_div_depths.pop(); self.skip -= 1
            self.depth -= 1
            return
        if tag in SKIP:
            self.buf = []; self.skip = max(0, self.skip - 1); return
        if tag in BLOCK:
            self._flush()
    def handle_data(self, data):
        if self.depth > 0 and self.skip == 0:
            self.buf.append(data)

BOILER = ("for release at", "for immediate release", "for media inquiries", "implementation note issued", "last update", "share")
FORMULA_MIN = re.compile(r"^(a (joint )?meeting of the federal open market committee|present:|minutes of the federal open market committee)", re.I)
DECISION_RE = re.compile(r"(decided to (raise|lower|maintain|keep|increase|reduce|leave)|reaffirmed its view that the current|target range for the federal funds rate (remains|at))", re.I)

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]

def parse(html, doc_type):
    html = fix_mojibake(html)
    p = _Article(); p.feed(html); p.close(); p._flush()
    blocks = [(k, t) for k, t in p.blocks if not t.lower().startswith(BOILER)]
    if doc_type == "FOMC_DECISION":
        paras = [t for k, t in blocks if k == "p" and len(t) >= 30]
        full = " ".join(paras)
        sents = sentences(full)
        first = sents[0] if sents else ""
        dec = next((s for s in sents if DECISION_RE.search(s) and "federal funds rate" in s.lower()), "")
        return dict(first=first, decision=dec, full=full, n_par=len(paras))
    # actas: partir por secciones (párrafo que empieza con el encabezado en <strong>)
    paras = [t for k, t in blocks if k == "p"]
    full = " ".join(paras)
    m = re.search(r"Participants['’] Views on Current Conditions and the Economic Outlook\s*(.*)", full, re.S)
    views = sentences(m.group(1))[0] if m else ""
    m2 = re.search(r"Committee Policy Actions?\s*(.*)", full, re.S)
    action = sentences(m2.group(1))[0] if m2 else ""
    return dict(first=views, decision=action, full=full, n_par=len(paras))

if __name__ == "__main__":
    sys.path.insert(0, ".")
    import pandas as pd
    from src.data.fomc import get_fomc_schedule
    raw = Path("data/raw/fomc")
    sched = get_fomc_schedule("2014-12-01", "2025-12-31")
    rows = []
    for _, r in sched.iterrows():
        h = (raw / f"{r.doc_id}.html").read_text(encoding="utf-8", errors="ignore")
        d = parse(h, r.event_type); d["doc"] = r.doc_id; d["type"] = r.event_type; d["len"] = len(d["full"])
        rows.append(d)
    df = pd.DataFrame(rows)
    for t, g in df.groupby("type"):
        print(t, "n", len(g), "len min/med/max", g["len"].min(), g["len"].median(), g["len"].max(),
              "sin first:", int((g["first"] == "").sum()), "sin decision:", int((g["decision"] == "").sum()),
              "mojibake:", int(g["full"].str.contains("\u00e2\u0080").sum()))
    dd = df[df.type == "FOMC_DECISION"]
    print(dd[dd.decision == ""][["doc", "first"]].to_string())
    for doc in ["decision_20141217", "decision_20151216", "decision_20191011", "decision_20200303", "decision_20200315", "decision_20200323", "decision_20220615", "decision_20251210"]:
        r = df[df.doc == doc].iloc[0]
        print("\n", doc, r["len"], "\n  FIRST:", r["first"][:260], "\n  DECISION:", r["decision"][:330], "\n  TAIL:", r["full"][-160:])
    mm = df[df.type == "FOMC_MINUTES"]
    print(mm[mm["first"] == ""][["doc"]].to_string())
    for doc in ["minutes_20150128", "minutes_20200315", "minutes_20220615", "minutes_20251029"]:
        r = df[df.doc == doc].iloc[0]
        print("\n", doc, r["len"], "\n  VIEWS:", r["first"][:300], "\n  ACTION:", r["decision"][:300])
    print(mm["first"].str.slice(0, 60).value_counts().head(8))
