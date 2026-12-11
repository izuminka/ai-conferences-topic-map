#!/usr/bin/env python3
"""Build the data files behind the NeurIPS 2026 topic map.

    python build_map.py              # reuse the shipped topic assignments (about a minute)
    python build_map.py --recluster  # recompute the layout and the topics from scratch

Reads the accepted-paper lists for NeurIPS 2023-2026 from the public
papercopilot/paperlists mirror (downloaded into data/ on first run) and writes
site/topics.json, site/papers.json and site/extras.json, which site/index.html loads.

The 150 topic names and 12 areas were written by hand for one particular
clustering. That clustering ships in labels/assignments.csv.gz and is reused by
default, so the names stay valid. Papers that are not in that file (for example
if the mirror has gained papers since) are placed in the nearest existing topic.
With --recluster the names no longer apply, so topics are named by their top terms.
"""
import argparse, collections, json, math, pathlib, re, urllib.request

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

HERE = pathlib.Path(__file__).resolve().parent
MIRROR = "https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips{year}.json"
YEARS = [2023, 2024, 2025, 2026]
NEW = 2026
OFFICIAL_MAIN_2026 = 7899   # main-track acceptances reported by the program chairs, 4 Dec 2026
KNN_LIFT = 40               # neighbours used for the "2026 concentration" signal
WAVE_MIN_PAPERS = 6
WAVE_MIN_GROWTH = 1.5       # share of 2026 papers / share of pooled 2023-25 papers
WAVE_MIN_Z = 2.0


# ----------------------------------------------------------------------------- data
def download(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        f = data_dir / f"nips{y}.json"
        if not f.exists():
            url = MIRROR.format(year=y)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, f)


def load_papers(data_dir):
    rows = []
    for y in YEARS:
        for x in json.load(open(data_dir / f"nips{y}.json", encoding="utf-8")):
            if x.get("status") not in ("Poster", "Spotlight", "Oral"):
                continue                                    # drop rejected and withdrawn
            rows.append(dict(
                year=y, id=str(x.get("id")), title=(x.get("title") or "").strip(),
                abstract=(x.get("abstract") or "").strip(), status=x["status"], track=x.get("track"),
                author=x.get("author") or "", aff_norm=x.get("aff_unique_norm") or "",
                aff_idx=x.get("aff_unique_index") or "", site=x.get("site") or "", gs=x.get("gs_citation")))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- text space
def tfidf(df):
    text = (df.title + ". ") * 3 + df.abstract              # title counted three times
    tf = TfidfVectorizer(sublinear_tf=True, min_df=5, max_df=0.25, ngram_range=(1, 2), stop_words="english",
                         max_features=200000, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    X = tf.fit_transform(text)
    return X, np.array(tf.get_feature_names_out())


def lsa(X, dims=300):
    return normalize(TruncatedSVD(n_components=dims, random_state=0, n_iter=7).fit_transform(X))


def top_terms(X, rows, gmean, mask, k):
    """Distinctive terms of a set of rows: mean tf-idf weighted by its ratio to the corpus mean."""
    cm = np.asarray(X[rows].mean(0)).ravel()
    score = cm * np.log1p(cm / gmean) * mask
    out = []
    for w in X_VOCAB[np.argsort(-score)[:30]]:
        if any(w in u.split() for u in out if " " in u):     # skip a word already inside a chosen phrase
            continue
        out.append(str(w))
        if len(out) == k:
            break
    return out


# ----------------------------------------------------------------------------- topics and layout
def recluster(E, k):
    import umap                                             # only needed for --recluster
    print("UMAP to 10 dimensions, k-means, UMAP to 2 dimensions (a few minutes)")
    u10 = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=0).fit_transform(E)
    topic = KMeans(k, n_init=10, random_state=0).fit_predict(u10)
    u2 = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.25, metric="cosine", random_state=0).fit_transform(E)
    return topic, u2[:, 0], u2[:, 1]


def reuse_assignments(df, E, path, k):
    a = pd.read_csv(path, dtype={"id": str})
    m = df[["year", "id"]].merge(a, on=["year", "id"], how="left")
    topic, x, y = m.topic.values.astype(float), m.x.values.astype(float), m.y.values.astype(float)
    miss = np.isnan(topic)
    if miss.any():
        print(f"{int(miss.sum())} papers are not in {path.name}: placing each in its nearest topic")
        known = ~miss
        cent = normalize(np.vstack([E[known & (topic == t)].mean(0) for t in range(k)]))
        topic[miss] = (E[miss] @ cent.T).argmax(1)
        idx = NearestNeighbors(n_neighbors=5, metric="cosine").fit(E[known]).kneighbors(E[miss], return_distance=False)
        x[miss], y[miss] = x[known][idx].mean(1), y[known][idx].mean(1)
    return topic.astype(int), x, y


# ----------------------------------------------------------------------------- new and growing clusters
def wave_change(counts, totals):
    """Classify a cluster using its counts in the same text space across all years."""
    current, earlier = counts[-1], sum(counts[:-1])
    if current < WAVE_MIN_PAPERS:
        return None
    if earlier == 0:
        return dict(trend="new", growth=None, z=None)
    current_N, earlier_N = totals[-1], sum(totals[:-1])
    growth = (current / current_N) / (earlier / earlier_N)
    pooled = (current + earlier) / (current_N + earlier_N)
    variance = pooled * (1 - pooled) * (1 / current_N + 1 / earlier_N)
    z = (current / current_N - earlier / earlier_N) / math.sqrt(max(variance, 1e-18))
    if growth < WAVE_MIN_GROWTH or z < WAVE_MIN_Z:
        return None
    return dict(trend="growing", growth=round(growth, 2), z=round(z, 2))


def find_waves(E, years, topic, totals):
    """Cluster all years within each topic, then retain new or growing subclusters."""
    waves = []
    totals = [totals[y] for y in YEARS]
    for t in np.unique(topic):
        rows = np.flatnonzero(topic == t)
        if len(rows) < WAVE_MIN_PAPERS or np.sum(years[rows] == NEW) < WAVE_MIN_PAPERS:
            continue
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.62,
                                         metric="cosine", linkage="average").fit_predict(E[rows])
        for gid in np.unique(labels):
            members = rows[labels == gid]
            counts = [int(np.sum(years[members] == y)) for y in YEARS]
            change = wave_change(counts, totals)
            if change:
                waves.append(dict(rows=members[years[members] == NEW], n_by_year=counts,
                                  topic=int(t), **change))
    return waves


# ----------------------------------------------------------------------------- institutions
def canon(a):
    al = a.lower()
    if "deepmind" in al or al == "google": return "Google / DeepMind"
    if "alibaba" in al: return "Alibaba"
    if "carnegie mellon" in al: return "Carnegie Mellon University"
    if al == "nanjing university": return "Nanjing University"
    if "technische universität münchen" in al: return "Technical University of Munich"
    if "shanghai ai lab" in al or "shanghai artificial intelligence lab" in al: return "Shanghai AI Laboratory"
    return a


FRONTIER = re.compile(r"\b(google|deepmind|openai|anthropic|meta|facebook|microsoft|apple|nvidia|amazon|xai)\b", re.I)
# Frontier universities: an editorial shortlist, edit to taste.
FRONTIER_ACADEMIC = re.compile(r"stanford|massachusetts institute of technology|\bmit\b|berkeley|carnegie mellon|\bcmu\b|princeton|harvard|university of washington|cornell|new york university|\bnyu\b|university of toronto|vector institute|\bmila\b|universit[ée] de montr[ée]al|university of montreal|university of oxford|university of cambridge|eth z[uü]rich|\beth\b|epfl|tsinghua|peking university", re.I)
NOT_COMPANY = re.compile(r"universit|institute of|college|school|academy|hospital|laborator(y|ies) of|cnrs|inria|riken|max planck|a\*star|agency for science", re.I)

COMPANY = (r"google|deepmind|microsoft|meta|facebook|openai|anthropic|apple|amazon|aws|nvidia|ibm|adobe|salesforce|alibaba|tencent|bytedance|tiktok|huawei|baidu|samsung|intel|qualcomm|sony|bosch|jd\.com|jd|ant group|xai|mistral|cohere|hugging ?face|netflix|uber|linkedin|snap|xiaomi|sensetime|meituan|kuaishou|naver|lg|nec|ntt|toyota|waymo|tesla|oracle|sap|jpmorgan|j\.p\. morgan|morgan stanley|jane street|citadel|two sigma|bloomberg|zhipu|moonshot|deepseek|minimax|stepfun|oppo|vivo|honor|didi|iflytek|megvii|horizon robotics|li auto|nio|xpeng|capital one|visa|mastercard|spotify|pinterest|ebay|paypal|databricks|snowflake|together ai|perplexity|scale ai|cerebras|groq|amd|siemens|philips|roche|genentech|novartis|pfizer|astrazeneca|sanofi|merck|gsk|bayer|isomorphic|recursion|insilico|ubisoft|electronic arts|disney|boston dynamics|figure ai|physical intelligence|skild|unitree|galbot|agibot|zoom|servicenow|workday|intuit|yahoo|rakuten|kakao|coupang|grab|shopee|sea ai|sea group|01\.ai|baichuan|inc|inc\.|ltd|ltd\.|limited|llc|corp|corporation|co\.|gmbh|technologies|technology co|company|group holding"
           r"|xiaohongshu|instadeep|china telecom|handshake|hewlett|criteo|lambda|sk telecom|korea telecom|changan|solverx|sword health|american international group|yandex|mws ai|united imaging|unipat|sambanova|dnotitia|ant international|ant research|cisco|snorkel|airbnb|capital fund|prior labs|bighat|digilab|kepler computing|deepnoid|jetbrains|pasqal|deepglint|world labs|squirrel ai|crowdstrike|palo alto networks|liquid ai|pricewaterhouse|sakana|booking\.com|canva|lenovo|royal bank|layer 6|sentient|pluralis|equistamp|kausable|lossfunk|matraix|zero gravity|noeri|sandgold|evolvent|pediamed|amp|labs|systems|networks|telecom|biosciences|bank|automobile|computing|enterprise|capital|financial|pharma|pharmaceuticals?|therapeutics|robotics|motors|semiconductors?|software|solutions|ventures|holdings?|securities|insurance|electronics|entertainment|games|consulting|startup|stealth")
IS_COMPANY = re.compile(r"\b(" + COMPANY + r")\b|\bai$|\.ai\b|\.com\b|\.io\b", re.I)
IS_ACADEMIC = re.compile(
    r"universit|univ\.|institut|college|school|academy|academia|hospital|laborator|polytechni|cnrs|inria|riken|max[- ]planck|a\*star|agency for science|kaist|postech|unist|gist|\beth\b|epfl|\bmila\b|\bmit\b|\bcmu\b|\bucla\b|\bucsd\b|\bnyu\b|\bkth\b|\bcea\b|\biit\b|\biisc\b|caltech|hochschule|école|ecole|politecnico|centre|center|research council|national lab|foundation|\bcsiro\b|\bnict\b|\baist\b|\bcispa\b|\bidiap\b|\bista\b|helmholtz|fraunhofer|leibniz|clinic|medical|ministry|government|observatory|museum"
    r"|virginia tech|shanghai ai lab|zhejiang lab|qiyuan lab|pengcheng|peng cheng|t[ée]l[ée]com paris|centralesup|universidad|universty|univeristy|commissariat|biohub|fondazione|forschungszentrum|scuola|fermilab|eurecom|unimelb|mbzuai|tu berlin|bifold|standord|stanford|berkeley|\buic\b|\busi\b|\bu\.$|jilin u|commonwealth scientific|georgia tech|\bens\b|\bucl\b|\bhkust\b|\bntu\b|\bnus\b|\bsjtu\b|\bustc\b|\bkaust\b|\bcuhk\b|\btum\b|\bnist\b|\bnasa\b|\bnih\b|national institutes|los alamos|oak ridge|argonne|lawrence|sandia|\bdfki\b|\bcifar\b|alan turing|vector institute|flatiron|simons|\bellis\b|\bcas\b", re.I)
NONPROFIT = re.compile(r"redwood research|transluce|\bmats\b|lawzero|\bmetr\b|far\.? ?ai|apollo research|allen institute|center for ai safety|goodfire", re.I)
BIG_TECH = re.compile(r"\b(google|deepmind|microsoft|meta|openai|anthropic|nvidia|amazon|apple|huawei|tencent|alibaba|bytedance|baidu|samsung|ibm|adobe|sony|bosch|toyota|intel|qualcomm)\b", re.I)


def sector(name):
    """'ind', 'aca' or 'other' for one institution name. Keyword rules; companies they miss fall into 'other'."""
    a = name.strip()
    if not a or re.fullmatch(r"(independent( researcher)?|none|n/a|unaffiliated|individual)", a, re.I): return "other"
    if NONPROFIT.search(a): return "other"
    if BIG_TECH.search(a) and not re.search(r"universit|college|school of", a, re.I): return "ind"
    if IS_ACADEMIC.search(a): return "aca"
    if IS_COMPANY.search(a): return "ind"
    return "other"


def author_sectors(aff_norm, aff_idx):
    """Number of industry authors and of classified authors on one paper (an author with both counts half)."""
    names = [s.strip() for s in aff_norm.split(";")]
    n_ind = n_aca = 0.0
    for slot in aff_idx.split(";"):
        cs = [sector(names[int(k)]) for k in re.split(r"[+,]", slot) if k.strip().isdigit() and int(k) < len(names)]
        if "ind" in cs and "aca" in cs: n_ind += .5; n_aca += .5
        elif "ind" in cs: n_ind += 1
        elif "aca" in cs: n_aca += 1
    return n_ind, n_ind + n_aca


# ----------------------------------------------------------------------------- helpers
def pct_rank(v):
    return pd.Series(v).rank(pct=True).values * 100


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)): return None if (math.isnan(o) or math.isinf(o)) else float(o)
    return o


def write_lines(path, records):
    """A JSON array with one record per line."""
    body = ",\n".join(json.dumps(clean(r), ensure_ascii=False, separators=(",", ":")) for r in records)
    path.write_text("[\n" + body + "\n]\n", encoding="utf-8")


def whole(v):
    return int(v) if float(v).is_integer() else round(float(v), 1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=pathlib.Path, default=HERE / "data")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "site")
    ap.add_argument("--labels", type=pathlib.Path, default=HERE / "labels")
    ap.add_argument("--recluster", action="store_true", help="recompute layout and topics; hand-written names are dropped")
    ap.add_argument("--k", type=int, default=150, help="number of topics with --recluster")
    args = ap.parse_args()

    download(args.data_dir)
    df = load_papers(args.data_dir)
    N = {y: int((df.year == y).sum()) for y in YEARS}
    print("accepted papers per year:", N)
    yr = df.year.values
    new, prior = yr == NEW, yr < NEW

    global X_VOCAB
    X, X_VOCAB = tfidf(df)
    gmean = np.asarray(X.mean(0)).ravel() + 1e-9
    print("tf-idf", X.shape, "-> LSA")
    E_all = lsa(X)

    # ---- topics, areas and map coordinates
    if args.recluster:
        K = args.k
        topic, mx, my = recluster(E_all, K)
        area_names, area_of = ["All topics"], [0] * K
        label = None
    else:
        tl = json.loads((args.labels / "topic_labels.json").read_text(encoding="utf-8"))
        area_names, K = tl["areas"], len(tl["topics"])
        label = [t["label"] for t in tl["topics"]]
        area_of = [t["area"] for t in tl["topics"]]
        topic, mx, my = reuse_assignments(df, E_all, args.labels / "assignments.csv.gz", K)
    df["topic"] = topic

    # ---- drop writing-style vocabulary: frequent terms spread evenly over topics
    Xb = (X > 0).astype(np.int8).tocsc()
    M = sp.csr_matrix((np.ones(len(df)), (np.arange(len(df)), topic)), shape=(len(df), K))
    TT = np.asarray((Xb.T.astype(np.float32) @ M).todense())           # term x topic document counts
    dft = TT.sum(1)
    q = np.bincount(topic, minlength=K) / len(df)
    Pt = TT / np.maximum(dft[:, None], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(Pt > 0, Pt * np.log2(Pt / q[None, :]), 0).sum(1)
    klc = kl - (K - 1) / (2 * np.maximum(dft, 1) * np.log(2))           # small-sample bias correction
    topical = (dft < 100) | (klc >= 0.6)
    print(f"vocabulary kept {int(topical.sum())} of {len(topical)}; frequent style terms dropped {int(((dft >= 100) & ~topical).sum())}")
    E = lsa(X[:, topical])
    if label is None:
        label = [", ".join(top_terms(X, np.where(topic == t)[0], gmean, topical, 3)) for t in range(K)]

    # ---- paper signals (2026 papers only)
    d = df[new].copy().reset_index(drop=True)
    En = E[new]
    dist_prior, _ = NearestNeighbors(n_neighbors=10, metric="cosine").fit(E[prior]).kneighbors(En)
    dist_peer, _ = NearestNeighbors(n_neighbors=11, metric="cosine").fit(En).kneighbors(En)
    _, nb = NearestNeighbors(n_neighbors=KNN_LIFT + 1, metric="cosine").fit(E).kneighbors(En)
    expected = N[NEW] / len(df)
    share_new = (yr[nb[:, 1:]] == NEW).mean(1)
    d["nov"] = pct_rank(dist_prior.mean(1))                 # distance to nearest 2023-25 papers
    d["crowd"] = pct_rank(1 - dist_peer[:, 1:].mean(1))     # similarity to nearest 2026 papers
    d["lift"] = share_new / expected                        # 2026 concentration

    # ---- institutions
    df["insts"] = df.aff_norm.map(lambda s: sorted({canon(a.strip()) for a in s.split(";") if a.strip()}))
    d["insts"] = df.loc[new, "insts"].values
    d["front_ind"] = d.insts.map(lambda L: any(FRONTIER.search(a) and not NOT_COMPANY.search(a) for a in L))
    d["front_aca"] = d.insts.map(lambda L: any(FRONTIER_ACADEMIC.search(a) for a in L))
    d["front"] = d.front_ind | d.front_aca                  # a frontier lab of either kind
    sec = np.array([author_sectors(a, i) for a, i in zip(d.aff_norm, d.aff_idx)])
    d["n_ind"], d["n_cls"] = sec[:, 0], sec[:, 1]
    known = d.n_cls > 0
    d["indfrac"] = np.where(known, d.n_ind / d.n_cls.where(known, 1), np.nan)
    d["mix"] = np.select([~known, d.indfrac == 0, d.indfrac == 1], ["unknown", "academia", "industry"], "mixed")
    mix_of = lambda s: [round(float((s == m).mean()), 3) for m in ("academia", "mixed", "industry")]

    # ---- citations: Google Scholar snapshot in the mirror (2023 and 2024 papers only)
    df["gsn"] = pd.to_numeric(df.gs, errors="coerce")
    df.loc[df.gsn < 0, "gsn"] = np.nan
    df["cite_pct"] = df.groupby("year").gsn.rank(pct=True) * 100

    # ---- map coordinates on a 0..1000 grid
    lo, hi = np.percentile(np.c_[mx, my], 0.2, axis=0), np.percentile(np.c_[mx, my], 99.8, axis=0)
    xy = np.clip((np.c_[mx, my][new] - lo) / (hi - lo), 0, 1)
    xy[:, 1] = 1 - xy[:, 1]
    XY = np.round(xy * 1000).astype(int)

    # ---- topic table
    n_by = np.array([[int(((yr == y) & (topic == t)).sum()) for y in YEARS] for t in range(K)])
    q75 = float(np.quantile(n_by[:, 3], 0.75))
    base_n, base_N = n_by[:, 1] + n_by[:, 2], N[2024] + N[2025]
    topics = []
    for t in range(K):
        n = n_by[t].tolist()
        g = ((n[3] + 0.5) / N[NEW]) / ((base_n[t] + 1) / base_N)       # share vs 2024-25 average, lightly smoothed
        pp = (base_n[t] + n[3]) / (base_N + N[NEW])
        z = (n[3] / N[NEW] - base_n[t] / base_N) / math.sqrt(max(pp * (1 - pp) * (1 / N[NEW] + 1 / base_N), 1e-18))
        g, z = round(g, 3), round(z, 2)
        if n[3] >= q75 and g >= 1.3 and z >= 2: status = "hot"
        elif n[3] < q75 and g >= 1.4 and z >= 1.5: status = "emerging"
        elif g <= 0.7 and z <= -2: status = "cooling"
        else: status = "steady"
        sub = d[d.topic == t]
        rows26 = np.where(d.topic.values == t)[0]
        inst_count = collections.Counter(a for L in sub.insts for a in L)
        earlier = {a for L in df[(df.topic == t) & prior].insts for a in L}
        with_inst = [L for L in sub.insts if L]
        cp = df[(df.topic == t) & df.cite_pct.notna()].cite_pct
        k = sub[sub.n_cls > 0]
        topics.append(dict(
            id=t, label=label[t], area=area_of[t], n=n, share=round(n[3] / N[NEW] * 100, 3), g=g, z=z, cls=status,
            lift=round(float(sub.lift.median()), 2), nov=round(float(sub.nov.median()), 1), crowd=round(float(sub.crowd.median()), 1),
            hl=int((sub.status != "Poster").sum()), ninst=len(inst_count), top=[a for a, _ in inst_count.most_common(5)],
            front=round(float(sub.front.mean()), 3), fsplit=[round(float(sub.front_ind.mean()), 3), round(float(sub.front_aca.mean()), 3)],
            newent=round(float(np.mean([not any(a in earlier for a in L) for L in with_inst])), 3) if with_inst else None,
            cite=round(float(cp.mean()), 1) if len(cp) >= 15 else None, ncite=int(len(cp)),
            terms=top_terms(X, np.where(topic == t)[0], gmean, topical, 7),
            cx=int(np.median(XY[rows26, 0])) if len(rows26) else 500, cy=int(np.median(XY[rows26, 1])) if len(rows26) else 500,
            indau=round(float(k.indfrac.mean()), 3) if len(k) else None, split=mix_of(k.mix) if len(k) else [0, 0, 0]))
    counts = collections.Counter(t["cls"] for t in topics)
    print("topic status:", dict(counts))

    # ---- new waves: comparable subclusters across all four years
    rows_new = np.where(new)[0]
    Xn = X[rows_new]
    new_index = np.full(len(df), -1, dtype=int)
    new_index[rows_new] = np.arange(len(d))
    try:
        hand = json.loads((args.labels / "pocket_labels.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        hand = {}
    pockets = []
    for wave in find_waves(E, yr, topic, N):
        members = new_index[wave.pop("rows")]
        terms = top_terms(Xn, members, gmean, topical, 6)
        pockets.append(dict(members=members, n=len(members), terms=terms, **wave,
                            ninst=len({a for L in d.insts.iloc[members] for a in L}), hl=int((d.status.iloc[members] != "Poster").sum()),
                            label=hand.get("|".join(terms[:3]), ", ".join(terms[:3]))))
    pockets.sort(key=lambda p: -p["n"])
    pocket_of = np.full(len(d), -1)
    for i, p in enumerate(pockets):
        pocket_of[p["members"]] = i
    print(f"new waves: {len(pockets)} groups, {sum(p['n'] for p in pockets)} papers")

    # ---- rising terms (thresholds adapted from the Emergence Score of Porter et al. 2019)
    dfy = {y: np.asarray(Xb[np.where(yr == y)[0]].sum(0)).ravel() for y in YEARS}
    base = dfy[2023] + dfy[2024] + dfy[2025]
    Nb = N[2023] + N[2024] + N[2025]
    ratio = ((dfy[NEW] + 0.5) / N[NEW]) / ((base + 1.0) / Nb)
    pp = (dfy[NEW] + base) / (N[NEW] + Nb)
    zt = (dfy[NEW] / N[NEW] - base / Nb) / np.sqrt(pp * (1 - pp) * (1 / N[NEW] + 1 / Nb) + 1e-12)
    cand = np.where((dfy[NEW] >= 12) & (ratio >= 2.5) & (base / Nb < 0.15) & (zt >= 4))[0]
    boiler = set("anonymous https github com code available open-source url project page release released".split())
    pos = {g: i for i, g in enumerate(rows_new)}
    Tn = np.asarray((Xb[rows_new].T.astype(np.float32) @ M[rows_new]).todense())
    top3 = np.sort(Tn, axis=1)[:, -3:].sum(1) / np.maximum(Tn.sum(1), 1)
    found = []
    for j in cand:
        w = str(X_VOCAB[j])
        if any(tok in boiler for tok in w.split()):
            continue
        docs = sorted(pos[g] for g in Xb[:, j].indices if g in pos)
        ninst = len({a for L in d.insts.iloc[docs] for a in L})
        if ninst >= 5:
            found.append(dict(kind="term", term=w, n=[int(dfy[y][j]) for y in YEARS], ratio=round(float(ratio[j]), 1), z=float(zt[j]),
                              ninst=ninst, new=bool(base[j] <= 2), topic=int(np.argmax(Tn[j])), docs=docs, j=int(j)))
    found.sort(key=lambda r: -r["z"])
    first = []                                              # drop near-duplicate wordings of the same phrase
    for r in found:
        s = set(r["docs"])
        if not any(len(s & o["set"]) / min(len(s), len(o["set"])) >= 0.8 and (set(r["term"].split()) & set(o["term"].split())) for o in first):
            first.append(dict(r, set=s))
    terms = []
    for r in first:                                         # keep topical terms, then drop terms covering the same papers
        j = r["j"]
        if top3[j] < 0.35 or (dft[j] >= 100 and klc[j] < 0.6) or r["n"][3] < 15:
            continue
        if any(len(r["set"] & o["set"]) / min(len(r["set"]), len(o["set"])) >= 0.7 for o in terms):
            continue
        terms.append(r)
    terms = [{k: (round(v, 1) if k == "z" else v) for k, v in r.items() if k not in ("set", "j")} for r in terms[:90]]

    # ---- write the three files the page loads
    args.out.mkdir(parents=True, exist_ok=True)
    write_lines(args.out / "topics.json", topics)
    st = {"Poster": 0, "Spotlight": 1, "Oral": 2}
    tr = {"main": 0, "Evaluations & Datasets": 1, "Position": 2}
    papers = []
    for i, r in enumerate(d.itertuples()):
        au = [a.strip() for a in r.author.split(";") if a.strip()]
        papers.append([int(XY[i, 0]), int(XY[i, 1]), int(r.topic), st[r.status], tr.get(r.track, 0), int(round(r.nov)), int(round(r.crowd)),
                       round(float(r.lift), 2), 2 * int(r.front_ind) + int(r.front_aca), int(pocket_of[i]), r.title,
                       (au[0] if au else "") + (f" +{len(au) - 1}" if len(au) > 1 else ""),
                       "; ".join(r.insts[:3]) + (f" +{len(r.insts) - 3}" if len(r.insts) > 3 else ""),
                       r.id, r.site.rsplit("/", 1)[-1], whole(r.n_ind), whole(r.n_cls)])
    write_lines(args.out / "papers.json", papers)
    k = d[d.n_cls > 0]
    meta = dict(kind="meta", n=N, areas=area_names, official_main_2026=OFFICIAL_MAIN_2026, sample_main_2026=int((d.track == "main").sum()),
                q75=q75, exp26=round(expected, 4),
                overall=dict(hl=int((d.status != "Poster").sum()), oral=int((d.status == "Oral").sum()), spot=int((d.status == "Spotlight").sum()),
                             front=round(float(d.front.mean()), 3), fsplit=[round(float(d.front_ind.mean()), 3), round(float(d.front_aca.mean()), 3)], indau=round(float(k.indfrac.mean()), 3), split=mix_of(k.mix)))
    extras = [meta] + [dict(kind="pocket", id=i, label=p["label"], n=p["n"], ninst=p["ninst"], hl=p["hl"], topic=p["topic"], terms=p["terms"],
                            n_by_year=p["n_by_year"], trend=p["trend"], growth=p["growth"], z=p["z"],
                            cx=int(np.median(XY[p["members"], 0])), cy=int(np.median(XY[p["members"], 1]))) for i, p in enumerate(pockets)] + terms
    write_lines(args.out / "extras.json", extras)
    print(f"wrote {len(papers)} papers, {len(topics)} topics, {len(pockets)} new waves, {len(terms)} rising terms to {args.out}")


if __name__ == "__main__":
    main()
