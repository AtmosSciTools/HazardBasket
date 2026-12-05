"""Build docs/index.html, the documentation of HazardBasket on one page with three tabs:

* Overview: README.md;
* User guide: MANUAL.md;
* API reference: every public function and class of the package, read from the code (signature and docstring),
  with an example for each, run on the Tsukuba sample when the page is built.

The Markdown files are converted with pandoc, so the page always matches them; the images they show are copied
into docs/img, so that docs/ can be served alone (GitHub Pages: branch main, folder /docs). Run from the repository root:

    python docs/make_docs.py

An example that fails stops the build, so the page never shows code that does not run.
"""
from __future__ import annotations

import contextlib
import html
import inspect
import io
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import hazardbasket as hb  # noqa: E402

REPO = "https://github.com/AtmosSciTools/HazardBasket"
SRC = f"{REPO}/blob/main/hazardbasket"
pd.set_option("display.width", 100); pd.set_option("display.max_columns", 12); pd.set_option("display.max_rows", 8); pd.set_option("display.precision", 3)
np.set_printoptions(precision=3, suppress=True, linewidth=100, threshold=40, edgeitems=3, legacy="1.25")

MODULES = [
    ("prepare", "Prepare", "Small helpers for daily data."),
    ("hazards", "Hazards", "Turn daily weather into 0/1 hazard days: calendar-day percentile thresholds and the one "
                           "builder for stations and grids."),
    ("baskets", "Baskets", "Group hazard days into baskets (transactions): fixed windows or declustered episodes."),
    ("cooccurrence", "Co-occurrence", "Which hazards occur together (compound) or follow one another (lagged association), "
                                      "judged against the year-shuffle reference."),
    ("anticipation", "Anticipation", "Rank the hazards that may come next, the next-day model and odds ratios, "
                                     "and the surprise of a combination."),
    ("spatial", "Spatial", "Learning across grid cells: compound regimes, cold start, lagged links between regions."),
    ("evaluate", "Evaluate", "Out-of-sample scores in unseen years and year-block bootstrap intervals."),
]
CONSTANTS = [("ORDER", "Every hazard the builder can make, in the order of its output."),
             ("GROUP", "Hazard → group (heat, cold, storm, dry), used for colours in figures."),
             ("STATION_COLUMNS", "Column names `build_hazards` looks for in a station table."),
             ("GRID_ORDER", "Hazards of the paper's grid demonstration."),
             ("EXTRA_ORDER", "Hazards that need sub-daily data (hourly rain, gusts).")]

# ---------------------------------------------------------------- examples (run in one namespace, in this order)
SETUP = '''import numpy as np, pandas as pd
import hazardbasket as hb
df = pd.read_csv("tests/sample/tsukuba_daily_1991-2020.csv", index_col="date", parse_dates=True)
items = hb.build_hazards(df, hb.Thresholds(base=(1991, 2020)))   # day x hazard 0/1
names = list(items.columns)
X, years, months = items.values.astype(float), items.index.year.values, items.index.month.values'''

GRID_SETUP = '''import xarray as xr
# a small grid: the station repeated on 2 x 3 cells with some noise, one cell without data
rng = np.random.default_rng(0)
ds = xr.Dataset({c: (("time", "lat", "lon"), df[c].values[:, None, None] + rng.normal(0, .5, (len(df), 2, 3)))
                 for c in ["pr", "tmax", "tmin", "rh"]},
                coords={"time": df.index, "lat": [36.0, 36.1], "lon": [140.0, 140.1, 140.2]})
ds = ds.where(~((ds.lat == 36.1) & (ds.lon == 140.2)))
Hx = hb.build_hazards(ds, hb.Thresholds(base=(1991, 2020)))
H = Hx.stack(cell=("lat", "lon")).transpose("time", "cell", "hazard").values   # (time, cell, hazard)
lat, lon = np.repeat([36.0, 36.1], 3), np.tile([140.0, 140.1, 140.2], 2)       # of each cell'''

EX = {
    "rel_humidity": 'hb.rel_humidity(np.array([30.0, 20.0]), np.array([15.0, 20.0]))',
    "doy365": 'hb.doy365(pd.to_datetime(["2020-02-28", "2020-03-01", "2021-03-01"]))',
    "Thresholds": 'th = hb.Thresholds(upper=95, base=(1991, 2020))\nth, th.lower',
    "build_hazards": '''df.columns.tolist()
items = hb.build_hazards(df, hb.Thresholds(base=(1991, 2020)))
items.sum()                       # hazard days in 30 years''',
    "available_items": 'hb.available_items(["pr", "tmax", "tmin"])',
    "seasonal_threshold": '''t = df.index[~((df.index.month == 2) & (df.index.day == 29))]
x = df.loc[t, "tmax"].values
thr = hb.seasonal_threshold(x, hb.doy365(t), np.ones(len(t), bool), q=90, window=15)
pd.Series(thr, t).loc["2020-01-01":"2020-01-03"]''',
    "seasonal_threshold_grid": '''t = df.index
x = np.c_[df.tmax.values, df.tmax.values + 1]          # (time, cell)
thr = hb.seasonal_threshold_grid(x, hb.doy365(t), np.ones(len(t), bool), q=90)
thr.shape, thr[200]''',
    "nanpercentile0": 'x = np.array([[1, 2], [np.nan, 4], [3, 6.]])\nhb.nanpercentile0(x, 50)',
    "rolling_sum": '''x = np.ones((8, 1)); x[3] = np.nan                 # 1 mm a day, one day missing
hb.rolling_sum(x, 5)[:, 0]          # first 4 days: window not complete; 1 of 5 missing: scaled to 5 days''',
    "use_legacy_names": 'hb.use_legacy_names(True); print(hb.ORDER[:3])\nhb.use_legacy_names(False); print(hb.ORDER[:3])',
    "fixed_windows": 'B = hb.fixed_windows(items, 5)\nB.iloc[:3]',
    "declustered_events": 'ev = hb.declustered_events(items, gap=1)\nlen(ev), ev.length.describe()[["mean", "max"]]',
    "hazard_cols": '''Bh = hb.hazard_cols(B, ["HEAVYRAIN", "HUMID"])
Bh.shape, Bh[Bh.sum(1) == 2][:3]             # baskets with both hazards''',
    "windows_grid": '__grid__\nhb.windows_grid(H, 5).shape                 # (window, cell, hazard)',
    "lift_matrix": '''L = hb.lift_matrix(hb.hazard_cols(B, names))
pd.DataFrame(L, names, names).loc[["WARMDAY", "HEAVYRAIN"], ["WARMNIGHT", "HUMID", "LOWSUN"]].round(2)''',
    "lagged": '''F = hb.lagged(X, 1, 3)                       # hazard j on any of the next 3 days
L3 = hb.lift_matrix(X, F)                    # lift(i today -> j within 3 days)
round(L3[names.index("HEAVYRAIN"), names.index("HUMID")], 2)''',
    "year_shuffle": '''Xs = hb.year_shuffle(X, years, np.random.default_rng(0))
X.sum(0)[:4], Xs.sum(0)[:4]                  # every hazard keeps its days''',
    "permutation_pvalues": '''obs, p = hb.permutation_pvalues(hb.lift_matrix, X, years, nperm=100)
p.shape, round(float(np.nanmin(p)), 3)''',
    "bh_fdr": 'hb.bh_fdr(np.array([0.001, 0.01, 0.03, 0.04, 0.5]))',
    "pair_table": '''pairs = hb.pair_table(X, names, years, nperm=100)
pairs.sort_values("lift", ascending=False).head(4)''',
    "triple_table": 'hb.triple_table(X, names, min_count=20).head(3)',
    "lift_per_cell": '__grid__\nhb.lift_per_cell(H).shape                   # (cell, hazard, hazard)',
    "cosine_per_cell": '__grid__\nC = hb.cosine_per_cell(hb.windows_grid(H, 5))\nC.shape, C[0, 0, :3]',
    "embedding_mds": '''cos = hb.BasketRecommender().fit(hb.hazard_cols(B, names)).cos_
xy = hb.embedding_mds(cos)
pd.DataFrame(xy, names, ["x", "y"]).head(3).round(2)''',
    "cosine_by_period": '''Ca, Cb = hb.cosine_by_period(hb.hazard_cols(B, names), B.year <= 2005, B.year > 2005)
i, j = names.index("HEAVYRAIN"), names.index("HUMID")
round(Ca[i, j], 2), round(Cb[i, j], 2)                # 1991-2005, 2006-2020''',
    "BasketRecommender": '''Bx = hb.hazard_cols(B, names)
rec = hb.BasketRecommender().fit(Bx[B.year <= 2010])
[names[j] for j in rec.rank([names.index("HEAVYRAIN")], "cf")[:3]]''',
    "design": 'hb.design(X, months, lags=3).shape            # 12 months + 3 days x hazards',
    "NextDayModel": '''train = years <= 2010
model = hb.NextDayModel().fit(X, months, train)
P = model.predict_proba(X, months)           # P[t, j]: hazard j on day t+1
P.shape, P[-1].round(2)''',
    "odds_ratio_matrix": '''OR = hb.odds_ratio_matrix(X, months, years <= 2010)
round(OR[names.index("HEAVYRAIN"), names.index("HUMID")], 2)''',
    "to_map": 'hb.to_map(np.array([1., 2, 3]), np.array([[True, False], [True, True]]))',
    "pair_vectors": '__grid__\nhb.pair_vectors(hb.cosine_per_cell(hb.windows_grid(H, 5))).shape   # (cell, pairs)',
    "compound_regimes": '''__grid__
C = hb.cosine_per_cell(hb.windows_grid(H, 5))
reg = hb.compound_regimes(np.nan_to_num(C[:5]), k=2)
reg["W"].shape, reg["dominant"]''',
    "basket_cosine": '__grid__\nhb.basket_cosine(H[:, 0, :], np.flatnonzero(years <= 2005)).shape',
    "regional_items": '''__grid__
R = hb.regional_items(H[:, :, 0], lat, lon, {"west": (35.9, 36.2, 139.9, 140.05),
                                             "east": (35.9, 36.2, 140.05, 140.3)})
R.shape, R.mean(0)''',
    "cold_start_coupling": '''__grid__
cs = hb.cold_start_coupling(H, years, test0=2011, lat=lat, lon=lon, lengths=(1, 3), n_donors=2, donor_years=10)
cs.groupby(["years", "method"]).mae.mean().unstack().round(3)    # error of each estimate''',
    "regional_lagged_lift": '''__grid__
out = hb.regional_lagged_lift(R, years, nperm=50, nboot=50)
sorted(out)''',
    "onset_baselines": '''sc = hb.onset_baselines(X, months, years <= 2010, rec.pop_)
t = int(np.flatnonzero((X.sum(1) > 0) & (years > 2010))[0])   # an onset day (>= 1 hazard) in the test years
sc["climatology"](t).round(2)''',
    "arm_lag_rules": '''conf = hb.arm_lag_rules(X, years <= 2010, horizon=4)
pd.Series(conf[names.index("WARMDAY")], names).nlargest(3).round(2)''',
    "arm_lag_scorer": 'score = hb.arm_lag_scorer(X, conf)\nscore(t).round(2)                            # t: the onset day above',
    "onset_recall_curves": '''R, used = hb.onset_recall_curves(X, years > 2010, rec, scorers={"arm_lag": score})
{m: R[m][:, 2].mean().round(3) for m in R}            # recall@3''',
    "basket_completion": '''ranks = hb.basket_completion(Bx[B.year > 2010], rec)
{m: np.mean(r == 1).round(3) for m, r in ranks.items()}   # hidden hazard ranked first''',
    "block_bootstrap_ci": '''est, lo, hi = hb.block_bootstrap_ci(R["cf"][:, 2], years[used], nboot=200)   # recall@3, years resampled
round(est, 3), (round(lo, 3), round(hi, 3))''',
    "auc_by_hazard": '''Y = np.roll(X, -1, 0)                        # hazards of the next day
pd.Series(hb.auc_by_hazard(Y, P, years > 2010), names).round(2).head(4)''',
}
FIRST = ["build_hazards", "Thresholds", "available_items"]
METHODS = {"BasketRecommender": ["fit", "scores", "rank", "surprise"], "NextDayModel": ["fit", "predict_proba"]}
EX_METHOD = {("BasketRecommender", "surprise"): '''round(rec.surprise(Bx[-1]), 2), round(rec.surprise(Bx[B.sum(1).argmax()]), 2)   # an ordinary and a crowded basket'''}


# ---------------------------------------------------------------- run the examples
class Runner:
    def __init__(self):
        self.ns: dict = {}
        self.grid = False
        self.run(SETUP)

    def run(self, code: str) -> str:
        """Run `code`; the value of a last bare expression is shown, as in a notebook."""
        if code.startswith("__grid__\n"):
            code = code[len("__grid__\n"):]
            if not self.grid:
                self.run(GRID_SETUP); self.grid = True
        lines = code.rstrip().split("\n")
        body, last = "\n".join(lines[:-1]), lines[-1]
        try:
            compile(last, "<ex>", "eval"); is_expr = not re.match(r"^\s*\w+\s*=[^=]", last)
        except SyntaxError:
            is_expr = False
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(body if is_expr else code, "<ex>", "exec"), self.ns)
            if is_expr:
                v = eval(compile(last, "<ex>", "eval"), self.ns)
                if v is not None:
                    print(repr(v) if not isinstance(v, (pd.DataFrame, pd.Series)) else v.to_string())
        out = buf.getvalue().rstrip("\n").split("\n")
        if len(out) > 14:
            out = out[:12] + ["..."]
        return "\n".join(out)


# ---------------------------------------------------------------- docstring to HTML
def inline(s: str) -> str:
    s = html.escape(s)
    return re.sub(r"``([^`]+)``|`([^`]+)`", lambda m: f"<code>{m.group(1) or m.group(2)}</code>", s)


SECTIONS = ("Parameters", "Returns", "Attributes", "Raises", "Warns", "See Also", "Examples")


def split_sections(doc: str):
    """numpydoc docstring -> (free text, [(section title, lines)])."""
    lines = doc.split("\n"); cuts = []
    for i in range(len(lines) - 1):
        if lines[i].strip() in SECTIONS and set(lines[i + 1].strip()) == {"-"}:
            cuts.append(i)
    if not cuts:
        return doc, []
    secs = [(lines[c].strip(), lines[c + 2:(cuts[k + 1] if k + 1 < len(cuts) else len(lines))]) for k, c in enumerate(cuts)]
    return "\n".join(lines[:cuts[0]]), secs


def section_html(title: str, lines: list) -> str:
    """A numpydoc section as a definition list: 'name : type' terms, indented descriptions."""
    if title == "Examples":
        code = "\n".join(l[4:] if l.startswith(">>> ") or l.startswith("... ") else l for l in lines).strip()
        return f"<div class='dsec'><h4>{title}</h4><pre class='plain'>{html.escape(code)}</pre></div>"
    entries = []
    for l in lines:
        if not l.strip():
            continue
        if not l.startswith(" "):
            entries.append([l.strip(), []])
        elif entries:
            entries[-1][1].append(l[4:] if l.startswith("    ") else l.strip())
    rows = []
    for term, body in entries:
        name, _, typ = term.partition(" : ")
        t = (f"<code class='pname'>{html.escape(name)}</code>" + (f" <span class='ptype'>{inline(typ)}</span>" if typ else "")
             if (typ or title in ("Parameters", "Attributes")) else f"<span class='ptype'>{inline(term)}</span>")
        rows.append(f"<dt>{t}</dt><dd>{doc_html(chr(10).join(body)) if body else ''}</dd>")
    return f"<div class='dsec'><h4>{title}</h4><dl>{''.join(rows)}</dl></div>"


def doc_html(doc: str) -> str:
    if not doc:
        return ""
    free, secs = split_sections(doc)
    if secs:
        return doc_html(free) + "".join(section_html(t, ls) for t, ls in secs)
    out, para, items, pre = [], [], [], []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>"); para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>"); items.clear()
        if pre:
            out.append("<pre class='plain'>" + html.escape("\n".join(pre)) + "</pre>"); pre.clear()

    for ln in doc.split("\n"):
        if not ln.strip():
            flush(); continue
        if ln.startswith("    ") and not items:
            if para:
                flush()
            pre.append(ln[4:]); continue
        if ln.lstrip().startswith(("* ", "- ")):
            if para or pre:
                p_items = items[:]; items.clear(); flush(); items.extend(p_items)
            items.append(ln.lstrip()[2:]); continue
        if items and ln.startswith("  "):
            items[-1] += " " + ln.strip(); continue
        if items:
            flush()
        para.append(ln.strip())
    flush()
    return "\n".join(out)


def first_line(doc: str) -> str:
    s = (doc or "").strip().split("\n\n")[0].replace("\n", " ")
    m = re.match(r"(.+?\.)(\s|$)", s)
    return m.group(1) if m else s


def sig_html(name: str, obj, method: bool = False) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return f"<span class='fn'>{name}</span>()"
    parts = []
    for p in sig.parameters.values():
        if method and p.name == "self":
            continue
        if p.kind is p.KEYWORD_ONLY and not any("*" == x for x in parts) and not any(
                q.kind is q.VAR_POSITIONAL for q in sig.parameters.values()):
            parts.append("*")
        s = f"<span class='pn'>{p.name}</span>"
        if p.annotation is not p.empty:
            ann = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", str(p.annotation))
            s += f": <span class='ty'>{html.escape(ann)}</span>"
        if p.default is not p.empty:
            d = p.default
            d = d.__name__ if callable(d) and hasattr(d, "__name__") else repr(d)
            s += f" = <span class='dv'>{html.escape(d)}</span>"
        parts.append(s)
    ret = ""
    if sig.return_annotation is not sig.empty and sig.return_annotation is not None:
        r = sig.return_annotation
        ret = f" → <span class='ty'>{html.escape(r if isinstance(r, str) else getattr(r, '__name__', str(r)))}</span>"
    joined = ", ".join(parts)
    if len(re.sub("<[^>]+>", "", joined)) > 70:
        joined = "<br>    " + ",<br>    ".join(parts) + "<br>"
    return f"<span class='fn'>{name}</span>({joined}){ret}"


PY_KW = r"\b(import|from|as|for|in|if|else|def|return|lambda|True|False|None|and|or|not|with)\b"


def highlight(code: str) -> str:
    out = []
    for ln in code.split("\n"):
        c = ""
        m = re.search(r"\s#\s", ln) or (re.match(r"#", ln))
        if m:
            k = m.start(); ln, c = ln[:k], ln[k:]
        tokens = re.split(r'("[^"]*"|\'[^\']*\')', ln)
        s = ""
        for i, tk in enumerate(tokens):
            if i % 2:
                s += f"<span class='st'>{html.escape(tk)}</span>"
            else:
                e = html.escape(tk, quote=False)
                e = re.sub(PY_KW, r"<span class='kw'>\1</span>", e)
                e = re.sub(r"\b(hb|np|pd|xr)\.", r"<span class='mo'>\1</span>.", e)
                e = re.sub(r"(?<![\w.])(\d+\.?\d*)", r"<span class='nu'>\1</span>", e)
                s += e
        if c:
            s += f"<span class='cm'>{html.escape(c)}</span>"
        out.append(s)
    return "\n".join(out)


def example_html(runner: Runner, code: str) -> str:
    out = runner.run(code)
    grid = code.startswith("__grid__\n"); shown = code.replace("__grid__\n", "")
    o = f"<pre class='out'>{html.escape(out)}</pre>" if out.strip() else ""
    tag = " · grid, see <a href='#shapes'>setup</a>" if grid else ""
    return (f"<div class='ex'><div class='exh'>Example{tag}</div><pre class='code'>{highlight(shown)}</pre>{o}</div>")


def src_link(obj) -> str:
    try:
        f = Path(inspect.getsourcefile(obj)).name; n = inspect.getsourcelines(obj)[1]
        return f"<a class='src' href='{SRC}/{f}#L{n}'>source</a>"
    except (TypeError, OSError):
        return ""


# ---------------------------------------------------------------- README and MANUAL
TAB_OF = {"README.md": "#overview", "MANUAL.md": "#guide", "docs/index.html": "#api"}


def md_html(path: str, prefix: str):
    """A Markdown file of the repository as HTML (pandoc), with its links made to work from docs/index.html, and the
    list of its level-2 and level-3 headings for the side menu."""
    out = subprocess.run(["pandoc", "-f", "gfm", "-t", "html", "--wrap=none", "--id-prefix=" + prefix, path], capture_output=True,
                         text=True, check=True).stdout

    def link(m):
        attr, url = m.group(1), m.group(2)
        if re.match(r"(https?:|mailto:|#)", url):
            return m.group(0)
        base, _, frag = url.partition("#")
        if base in TAB_OF:
            return f'{attr}="{TAB_OF[base]}"'
        if attr == "src":                                 # images: copied into docs/img, so that docs/ stands alone
            name = url.replace("/", "_")
            (ROOT / "docs" / "img").mkdir(exist_ok=True)
            shutil.copyfile(ROOT / url, ROOT / "docs" / "img" / name)
            return f'src="img/{name}"'
        return f'{attr}="{REPO}/blob/main/{url}"'

    out = re.sub(r'(href|src)="([^"]+)"', link, out)
    public = {n for n in dir(hb) if not n.startswith("_") and (inspect.isfunction(getattr(hb, n)) or inspect.isclass(getattr(hb, n)))}
    out = re.sub(r"<code>(?:hb\.)?(\w+)(\(\))?</code>",                      # function names link to the API reference
                 lambda m: f"<a href='#{m.group(1)}'>{m.group(0)}</a>" if m.group(1) in public else m.group(0), out)
    heads = [(int(lv), i, re.sub("<[^>]+>", "", t)) for lv, i, t in
             re.findall(r'<h([23]) id="([^"]+)"[^>]*>(.*?)</h\1>', out, re.S)]
    return out, heads


def md_nav(heads) -> str:
    out = []
    for lv, i, t in heads:
        t = html.escape(" ".join(html.unescape(t).split()))
        out.append(f"<div class='navm'><a href='#{i}'>{t}</a></div>" if lv == 2 else
                   f"<ul class='sub'><li><a href='#{i}'>{t}</a></li></ul>")
    return "".join(out)


# ---------------------------------------------------------------- page
def build() -> str:
    runner = Runner()
    nav, body, index = [], [], []
    n_ex = 0
    for mod, title, blurb in MODULES:
        m = getattr(hb, mod)
        objs = [(n, o) for n, o in vars(m).items() if not n.startswith("_") and getattr(o, "__module__", "") == m.__name__
                and (inspect.isfunction(o) or inspect.isclass(o)) and hasattr(hb, n)]
        objs.sort(key=lambda x: FIRST.index(x[0]) if x[0] in FIRST else len(FIRST))   # main entry points first
        mdoc = inspect.getdoc(m) or ""
        mdoc = re.sub(r"^Step \d+ · ", "", mdoc)
        nav.append(f"<div class='navm'><a href='#{mod}'>{title}</a><span class='mn'>hb.{mod}</span></div><ul>"
                   + "".join(f"<li><a href='#{n}' data-k='{n.lower()}'>{n}</a></li>" for n, _ in objs) + "</ul>")
        rows = "".join(f"<tr><td><a href='#{n}'><code>{n}</code></a></td><td>{inline(first_line(inspect.getdoc(o)))}</td></tr>"
                       for n, o in objs)
        sec = [f"<section class='mod' id='{mod}'><div class='eyebrow'>Module · <code>hazardbasket.{mod}</code></div>"
               f"<h2>{title}</h2><p class='lead'>{inline(blurb)}</p>{doc_html(mdoc)}"
               f"<table class='summary'><tbody>{rows}</tbody></table>"]
        for n, o in objs:
            kind = "class" if inspect.isclass(o) else "function"
            index.append((n, mod, first_line(inspect.getdoc(o))))
            sec.append(f"<article class='api' id='{n}'><div class='sig'><span class='kind'>{kind}</span>"
                       f"<code>hb.{sig_html(n, o)}</code>{src_link(o)}</div>"
                       f"<div class='doc'>{doc_html(inspect.getdoc(o) or '')}")
            if n in EX:
                sec.append(example_html(runner, EX[n])); n_ex += 1
            for meth in METHODS.get(n, []):
                f = getattr(o, meth)
                sec.append(f"<div class='meth' id='{n}.{meth}'><div class='sig'><span class='kind'>method</span>"
                           f"<code>{sig_html(meth, f, method=True)}</code></div>{doc_html(inspect.getdoc(f) or '')}")
                if (n, meth) in EX_METHOD:
                    sec.append(example_html(runner, EX_METHOD[(n, meth)])); n_ex += 1
                sec.append("</div>")
            sec.append("</div></article>")
        sec.append("</section>")
        body.append("".join(sec))
        if mod == "hazards":
            body.append(constants_html())

    missing = [n for n, *_ in index if n not in EX]
    hz = hazards_table()
    readme, rh = md_html("README.md", "ov-"); manual, mh = md_html("MANUAL.md", "gd-")
    page = TEMPLATE.format(version=hb.__version__, nav="".join(nav), body="".join(body), hazards=hz,
                           readme=readme, manual=manual, nav_readme=md_nav(rh), nav_manual=md_nav(mh),
                           nfun=len(index), nex=n_ex, setup=highlight(SETUP), grid_setup=highlight(GRID_SETUP), css=CSS, js=JS)
    return page, len(index), n_ex, missing


def constants_html() -> str:
    rows = "".join(f"<tr><td><code>hb.{n}</code></td><td>{inline(d)}</td><td><code>"
                   f"{html.escape(repr(getattr(hb, n)) if not isinstance(getattr(hb, n), dict) else '{' + ', '.join(f'{k}: {v}' for k, v in list(getattr(hb, n).items())[:4]) + ', …}')}"
                   f"</code></td></tr>" for n, d in CONSTANTS)
    return (f"<section class='mod' id='constants'><div class='eyebrow'>Module · <code>hazardbasket.hazards</code></div>"
            f"<h2>Constants</h2><table class='summary const'><tbody>{rows}</tbody></table></section>")


def hazards_table() -> str:
    col = {"tmax": "tmax", "tmin": "tmin", "precip": "pr", "rh": "rh", "rhmin": "rhmin", "rad": "sun",
           "pr1h": "pr1h", "gust": "gust"}
    rows = []
    for v, hs in hb.hazards.HAZARDS_OF:
        chips = " ".join(f"<span class='chip g-{hb.GROUP[h]}'>{h}</span>" for h in hs)
        rows.append(f"<tr><td><code>{col[v]}</code></td><td>{chips}</td></tr>")
    return "<table class='summary hz'><thead><tr><th>Column</th><th>Hazards it gives</th></tr></thead><tbody>" + \
        "".join(rows) + "</tbody></table>"


CSS = r"""
:root{--bg:#ffffff;--bg2:#f6f7f9;--bg3:#eef1f5;--fg:#1d2330;--fg2:#4a5468;--fg3:#7a8499;--line:#e3e7ee;
--acc:#c2410c;--acc2:#fff1e8;--link:#1f5fbf;--code:#0f1726;--codebg:#f3f5f8;--outbg:#fbfbfc;
--kw:#9a3412;--st:#15803d;--nu:#7c3aed;--cm:#8a93a6;--mo:#1f5fbf;
--heat:#d6453d;--cold:#2f6db3;--storm:#2a9d8f;--dry:#b7791f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#11141a;--bg2:#161a22;--bg3:#1d222c;
--fg:#e6e9ef;--fg2:#b3bac8;--fg3:#808a9d;--line:#272d39;--acc:#fb923c;--acc2:#2a1d14;--link:#7fb0ff;--code:#e6e9ef;
--codebg:#1a1f28;--outbg:#151920;--kw:#fdba74;--st:#86efac;--nu:#c4b5fd;--cm:#6b7385;--mo:#7fb0ff}}
:root[data-theme="dark"]{--bg:#11141a;--bg2:#161a22;--bg3:#1d222c;--fg:#e6e9ef;--fg2:#b3bac8;--fg3:#808a9d;
--line:#272d39;--acc:#fb923c;--acc2:#2a1d14;--link:#7fb0ff;--code:#e6e9ef;--codebg:#1a1f28;--outbg:#151920;
--kw:#fdba74;--st:#86efac;--nu:#c4b5fd;--cm:#6b7385;--mo:#7fb0ff}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",
Inter,Helvetica,Arial,sans-serif}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
code,pre{font-family:"SF Mono",ui-monospace,Menlo,Consolas,monospace;font-size:13px}
p code,li code,td code{background:var(--codebg);padding:1px 5px;border-radius:4px;color:var(--code)}
header.top{position:sticky;top:0;z-index:10;height:56px;display:flex;align-items:center;gap:16px;padding:0 20px;
background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.brand{font-weight:700;font-size:17px;color:var(--fg);letter-spacing:-.01em;white-space:nowrap}
.brand b{color:var(--acc)}.ver{font-size:12px;color:var(--fg3);border:1px solid var(--line);border-radius:20px;
padding:1px 8px;white-space:nowrap}
.top .sp{flex:1}.top a.gh{color:var(--fg2);font-size:14px;white-space:nowrap}
#q{width:240px;max-width:40vw;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg2);
color:var(--fg);font:inherit;font-size:14px}
#theme{border:1px solid var(--line);background:var(--bg2);color:var(--fg2);border-radius:8px;padding:5px 9px;
cursor:pointer;font-size:14px}
.wrap{display:grid;grid-template-columns:260px minmax(0,1fr);max-width:1320px;margin:0 auto}
nav.side{position:sticky;top:56px;height:calc(100vh - 56px);overflow:auto;padding:18px 14px 40px 20px;
border-right:1px solid var(--line);font-size:14px}
nav.side .grp{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--fg3);margin:18px 0 6px}
.navm{display:flex;justify-content:space-between;align-items:baseline;margin-top:10px}
.navm a{font-weight:600;color:var(--fg)}.mn{font-size:11px;color:var(--fg3);font-family:ui-monospace,Menlo,monospace}
nav.side ul{list-style:none;margin:4px 0 0;padding:0 0 0 10px;border-left:1px solid var(--line)}
nav.side li a{display:block;padding:1px 8px;color:var(--fg2);font-family:ui-monospace,Menlo,monospace;font-size:12.5px;
border-radius:4px}
nav.side li a:hover,nav.side li a.on{background:var(--acc2);color:var(--acc);text-decoration:none}
nav.side li.hide{display:none}
main{padding:28px 40px 120px;min-width:0}
.hero{padding:26px 0 30px;border-bottom:1px solid var(--line);margin-bottom:10px}
.hero h1{font-size:34px;line-height:1.15;margin:0 0 10px;letter-spacing:-.02em}
.hero p{color:var(--fg2);max-width:760px;margin:0 0 6px;font-size:16px}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.stat{background:var(--bg2);border:1px solid var(--line);border-radius:10px;padding:8px 14px;font-size:13px;color:var(--fg2)}
.stat b{display:block;font-size:20px;color:var(--fg)}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:22px 0 6px}
.step{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:var(--bg2);position:relative}
.step .n{font-size:11px;color:var(--acc);font-weight:700;letter-spacing:.06em}
.step a{display:block;font-weight:600;color:var(--fg);margin:2px 0}.step span{font-size:12.5px;color:var(--fg3)}
h2{font-size:26px;margin:4px 0 6px;letter-spacing:-.015em}
h3{font-size:18px;margin:28px 0 8px}
section.mod{padding-top:34px;margin-top:20px;border-top:1px solid var(--line)}
section.intro{padding-top:20px}
.eyebrow{font-size:12px;color:var(--fg3);text-transform:uppercase;letter-spacing:.07em}
.eyebrow code{text-transform:none;letter-spacing:0;background:none;padding:0;color:var(--fg3)}
.lead{font-size:16px;color:var(--fg2);margin:4px 0 10px}
table.summary{border-collapse:collapse;width:100%;margin:14px 0 6px;font-size:14px}
table.summary td,table.summary th{border-bottom:1px solid var(--line);padding:7px 10px;vertical-align:top;text-align:left}
table.summary th{font-size:12px;color:var(--fg3);font-weight:600;text-transform:uppercase;letter-spacing:.05em}
table.summary td:first-child{white-space:nowrap;width:1%}
table.const td:last-child code{font-size:12px;word-break:break-word;white-space:normal}
article.api{margin:26px 0 10px;border:1px solid var(--line);border-radius:12px;overflow:hidden}
.sig{background:var(--bg2);padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:flex-start}
.sig code{white-space:pre-wrap;flex:1;color:var(--fg);font-size:13.5px;line-height:1.55}
.kind{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--acc);background:var(--acc2);
border-radius:5px;padding:2px 7px;margin-top:2px;white-space:nowrap}
.fn{font-weight:700}.pn{color:var(--fg)}.ty{color:var(--fg3)}.dv{color:var(--nu)}
a.src{font-size:12px;color:var(--fg3);white-space:nowrap;margin-top:2px}
.dsec{margin:14px 0 6px}.dsec h4{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--fg3);
margin:0 0 6px;padding-bottom:4px;border-bottom:1px solid var(--line)}
.dsec dl{margin:0;display:grid;grid-template-columns:minmax(120px,max-content) 1fr;gap:4px 16px}
.dsec dt{padding:3px 0}.dsec dd{margin:0;padding:3px 0}.dsec dd p{margin:0 0 4px}.dsec dd ul{margin:2px 0}
.pname{font-weight:700;background:none!important;padding:0!important}.ptype{color:var(--fg3);font-size:13px}
.ptype code{background:none!important;padding:0!important;color:var(--fg3)}
@media (max-width:600px){.dsec dl{grid-template-columns:1fr}.dsec dd{padding:0 0 6px 12px}}
.doc{padding:4px 18px 14px}.doc p{margin:10px 0}.doc ul{margin:8px 0;padding-left:22px}.doc li{margin:4px 0}
pre.plain{background:var(--codebg);padding:10px 12px;border-radius:8px;overflow:auto}
.meth{margin:14px 0 4px;border:1px solid var(--line);border-radius:10px;overflow:hidden}
.meth .sig{background:var(--bg3)}.meth>p,.meth>ul{margin:10px 14px}.meth .ex{margin:10px 14px 14px}
.ex{margin:14px 0 4px;border:1px solid var(--line);border-radius:10px;overflow:hidden}
.exh{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--fg3);padding:6px 12px;background:var(--bg2);
border-bottom:1px solid var(--line)}
pre.code{margin:0;padding:12px 14px;background:var(--codebg);color:var(--code);overflow:auto}
pre.out{margin:0;padding:10px 14px;background:var(--outbg);color:var(--fg2);border-top:1px dashed var(--line);overflow:auto;
font-size:12.5px}
pre.out::before{content:"Out";display:block;font-size:10px;letter-spacing:.08em;color:var(--fg3);margin-bottom:4px}
.kw{color:var(--kw)}.st{color:var(--st)}.nu{color:var(--nu)}.cm{color:var(--cm);font-style:italic}.mo{color:var(--mo)}
.chip{display:inline-block;font-size:12px;font-weight:600;border-radius:20px;padding:1px 9px;margin:1px 2px;color:#fff;
font-family:ui-monospace,Menlo,monospace}
.g-heat{background:var(--heat)}.g-cold{background:var(--cold)}.g-storm{background:var(--storm)}.g-dry{background:var(--dry)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.note{border-left:3px solid var(--acc);background:var(--acc2);padding:10px 14px;border-radius:0 8px 8px 0;margin:14px 0;
font-size:14px}
.tabs{display:flex;gap:4px;margin-left:18px}
.tabs a{color:var(--fg2);font-size:14px;font-weight:600;padding:6px 12px;border-radius:8px;white-space:nowrap}
.tabs a:hover{background:var(--bg2);text-decoration:none}.tabs a.on{color:var(--acc);background:var(--acc2)}
.tab{display:none}.tab.on{display:block}.sidegrp{display:none}.sidegrp.on{display:block}
nav.side ul.sub{margin:0;border-left:1px solid var(--line)}
nav.side ul.sub a{font-family:inherit;font-size:13px}
.md{max-width:900px}.md h1{font-size:32px;letter-spacing:-.02em;margin:18px 0 12px}
.md h2{margin-top:44px;padding-top:18px;border-top:1px solid var(--line)}.md h3{margin-top:30px}
.md img{max-width:100%;height:auto;border-radius:8px}.md p img[alt*="badge" i],.md a img[src*="badge"]{border-radius:0}
.md pre{background:var(--codebg);padding:12px 14px;border-radius:8px;overflow:auto}
.md pre code{background:none;padding:0}.md table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;
display:block;overflow-x:auto}
.md th,.md td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
.md th{font-size:12px;color:var(--fg3);text-transform:uppercase;letter-spacing:.05em}
.md blockquote{border-left:3px solid var(--acc);background:var(--acc2);margin:14px 0;padding:6px 14px;border-radius:0 8px 8px 0}
.by{font-size:15px;color:var(--fg2);margin:0 0 12px}.fauthor{font-size:14px;color:var(--fg2);margin-bottom:6px}
.top a.lab{font-size:13px}
footer{margin-top:60px;color:var(--fg3);font-size:13px;border-top:1px solid var(--line);padding-top:16px}
#menu{display:none;border:1px solid var(--line);background:var(--bg2);color:var(--fg2);border-radius:8px;padding:5px 9px}
@media (max-width:900px){.wrap{grid-template-columns:minmax(0,1fr)}nav.side{display:none;position:fixed;top:56px;left:0;right:0;
bottom:0;height:auto;background:var(--bg);z-index:9;border:0}body.navopen nav.side{display:block}
#menu{display:block}main{padding:18px 16px 80px}.cols{grid-template-columns:1fr}.hero h1{font-size:26px}
#q{width:auto;min-width:0;flex:1 1 90px}.top .sp{display:none}table.summary td:first-child{white-space:normal}.top a.gh,.ver,.brand{display:none}.tabs{margin-left:4px}.tabs a{padding:6px 7px;font-size:13px}.sig{flex-wrap:wrap}}
"""

JS = r"""
const q=document.getElementById('q');
q.addEventListener('input',()=>{const s=q.value.trim().toLowerCase();
document.querySelectorAll('nav.side li').forEach(li=>{const k=li.querySelector('a').dataset.k;
li.classList.toggle('hide',!!s&&!k.includes(s));});});
q.addEventListener('keydown',e=>{if(e.key==='Enter'){const a=[...document.querySelectorAll('nav.side li:not(.hide) a')][0];
if(a){location.hash=a.getAttribute('href');document.body.classList.remove('navopen');}}});
document.addEventListener('keydown',e=>{if(e.key==='/'&&document.activeElement!==q){e.preventDefault();q.focus();}});
const root=document.documentElement;
try{const t=localStorage.getItem('hb-theme');if(t)root.dataset.theme=t;}catch(e){}
document.getElementById('theme').onclick=()=>{const dark=root.dataset.theme?root.dataset.theme==='dark':
matchMedia('(prefers-color-scheme: dark)').matches;root.dataset.theme=dark?'light':'dark';
try{localStorage.setItem('hb-theme',root.dataset.theme);}catch(e){}};
document.getElementById('menu').onclick=()=>document.body.classList.toggle('navopen');
document.querySelectorAll('nav.side a').forEach(a=>a.addEventListener('click',()=>document.body.classList.remove('navopen')));
function route(){const id=decodeURIComponent(location.hash.slice(1))||'overview';
const el=document.getElementById(id)||document.getElementById('overview');const tab=el.closest('.tab')||el;
const t=tab.dataset.t;document.querySelectorAll('.tab,.sidegrp').forEach(e=>e.classList.toggle('on',e.dataset.t===t));
document.querySelectorAll('.tabs a').forEach(a=>a.classList.toggle('on',a.dataset.t===t));
if(el===tab)scrollTo(0,0);else el.scrollIntoView();}
addEventListener('hashchange',route);route();
q.addEventListener('focus',()=>{if(!document.getElementById('api').classList.contains('on'))location.hash='api';});
const links=[...document.querySelectorAll('nav.side li a')];
const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){links.forEach(l=>l.classList.toggle('on',
l.getAttribute('href')==='#'+e.target.id));}});},{rootMargin:'-60px 0px -75% 0px'});
document.querySelectorAll('article.api').forEach(a=>obs.observe(a));
"""

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HazardBasket documentation</title>
<meta name="description" content="HazardBasket {version}: overview, user guide and API reference with examples.">
<style>{css}</style></head>
<body>
<header class="top"><button id="menu" aria-label="Menu">☰</button>
<span class="brand">Hazard<b>Basket</b></span><span class="ver">v{version}</span>
<nav class="tabs"><a data-t="overview" href="#overview">Overview</a><a data-t="guide" href="#guide">User guide</a>
<a data-t="api" href="#api">API reference</a></nav><span class="sp"></span>
<input id="q" type="search" placeholder="Search functions  ( / )" aria-label="Search functions">
<button id="theme" aria-label="Light or dark">◐</button>
<a class="gh lab" href="https://atmospheric-informatics.github.io/">Atmospheric Informatics Lab · CCS, University of Tsukuba ↗</a>
<a class="gh" href="https://github.com/AtmosSciTools/HazardBasket">GitHub ↗</a></header>
<div class="wrap">
<nav class="side">
<div class="sidegrp" data-t="overview"><div class="grp">Overview</div>{nav_readme}</div>
<div class="sidegrp" data-t="guide"><div class="grp">User guide</div>{nav_manual}</div>
<div class="sidegrp" data-t="api"><div class="grp">Guide</div>
<div class="navm"><a href="#start">Getting started</a></div>
<div class="navm"><a href="#shapes">Data and shapes</a></div>
<div class="navm"><a href="#hazards-list">The hazards</a></div>
<div class="grp">API reference</div>
{nav}
<div class="navm"><a href="#constants">Constants</a></div></div>
</nav>
<main>
<div class="tab md" data-t="overview" id="overview">{readme}</div>
<div class="tab md" data-t="guide" id="guide">{manual}</div>
<div class="tab" data-t="api" id="api">
<div class="hero">
<h1>HazardBasket API reference</h1>
<p class="by">by <a href="https://atmospheric-informatics.github.io/">Quang-Van Doan</a> · <a href="https://atmospheric-informatics.github.io/">Atmospheric Informatics Laboratory</a> ·
<a href="https://www.ccs.tsukuba.ac.jp/eng/">Center for Computational Sciences (CCS)</a>, University of Tsukuba</p>
<p>Market-basket and recommender-system tools for compound weather hazards and their temporal associations: daily hazards are items,
days or short windows are baskets, and every pattern is judged against an explicit reference.</p>
<p>Every function below is called as <code>hb.name</code> after <code>import hazardbasket as hb</code>. The examples
run on the Tsukuba sample of the repository; their outputs are real, made when this page was built.</p>
<div class="stats"><div class="stat"><b>{nfun}</b>functions and classes</div><div class="stat"><b>7</b>modules</div>
<div class="stat"><b>{nex}</b>examples, all run</div><div class="stat"><b>11</b>hazards</div></div>
<div class="flow">
<div class="step"><div class="n">STEP 1</div><a href="#build_hazards">Hazards</a><span>build_hazards</span></div>
<div class="step"><div class="n">STEP 2</div><a href="#baskets">Baskets</a><span>fixed_windows</span></div>
<div class="step"><div class="n">STEP 3</div><a href="#cooccurrence">Together?</a><span>lift_matrix, pair_table</span></div>
<div class="step"><div class="n">STEP 4</div><a href="#lagged">What follows?</a><span>lagged, odds_ratio_matrix</span></div>
<div class="step"><div class="n">STEP 5</div><a href="#anticipation">What next?</a><span>BasketRecommender</span></div>
<div class="step"><div class="n">STEP 6</div><a href="#evaluate">Does it help?</a><span>onset_recall_curves</span></div>
</div></div>

<section class="intro" id="start"><h2>Getting started</h2>
<p>Install from GitHub, read your data with pandas or xarray, and give them to <code>build_hazards</code>. Every
other function works on the 0/1 hazard table it returns. The examples on this page share this setup:</p>
<pre class="plain">pip install git+https://github.com/AtmosSciTools/HazardBasket</pre>
<div class="ex"><div class="exh">Setup of the examples</div><pre class="code">{setup}</pre></div>
<p>The <a href="#guide">user guide</a> explains
the workflow and the choices; <a href="https://github.com/AtmosSciTools/HazardBasket/blob/main/tests/end_to_end_tsukuba.ipynb">
tests/end_to_end_tsukuba.ipynb</a> runs it from start to end with a figure at each step.</p></section>

<section class="mod" id="shapes"><h2>Data and shapes</h2>
<div class="cols"><div><h3>One station</h3><ul>
<li>Input: a pandas DataFrame, one row per day, indexed by date.</li>
<li>Hazards: a day × hazard 0/1 DataFrame (<code>items</code>).</li>
<li>Station functions take <code>X</code> = <code>items.values</code>, a (time, hazard) array, and the
<code>years</code> of its rows for the year-shuffle test.</li></ul></div>
<div><h3>A grid</h3><ul>
<li>Input: an xarray Dataset with a <code>time</code> dimension and any spatial dimensions.</li>
<li>Hazards: a DataArray (time, lat, lon, hazard).</li>
<li>The <code>*_per_cell</code> and <code>spatial</code> functions take a (time, cell, hazard) array:
<code>H.stack(cell=("lat", "lon")).transpose("time", "cell", "hazard").values</code>.</li></ul></div></div>
<div class="note">Thresholds come from base years that must lie inside the data (default 1981–2010), and 29 February
is removed by <code>build_hazards</code>. Hazards made in another way can enter directly as a day × hazard 0/1
table.</div>
<div class="ex"><div class="exh">Setup of the grid examples (marked "grid" below)</div><pre class="code">{grid_setup}</pre></div>
</section>

<section class="mod" id="hazards-list"><h2>The hazards</h2>
<p><code>build_hazards</code> finds the variables by name and makes the hazards they allow; a variable that is
missing gives none, and a warning names the hazards left out. Colours mark the groups heat, cold, storm and dry.</p>
{hazards}</section>

{body}

</div>
<footer><div class="fauthor">Developed by <b>Quang-Van Doan</b>, <a href="https://atmospheric-informatics.github.io/">Atmospheric Informatics
Laboratory</a>, <a href="https://www.ccs.tsukuba.ac.jp/eng/">Center for Computational Sciences (CCS)</a>, University of Tsukuba, Japan.</div>
HazardBasket {version} · MIT licence · built from README.md, MANUAL.md and the docstrings of the package by
<code>docs/make_docs.py</code>.</footer>
</main></div>
<script>{js}</script>
</body></html>
"""

if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    page, nfun, nex, missing = build()
    (ROOT / "docs" / "index.html").write_text(page)
    print(f"wrote docs/index.html: README, MANUAL, {nfun} functions and classes, {nex} examples run"
          + (f"; no example: {', '.join(missing)}" if missing else ""))
