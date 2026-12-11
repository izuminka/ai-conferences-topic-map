#!/usr/bin/env python3
"""Build the data files behind the NeurIPS, ICLR and ICML 2026 topic maps.

    python build_map.py                # every view, reusing the shipped topic assignments
    python build_map.py --view neurips # one view: neurips, iclr, icml or all (the three venues together)
    python build_map.py --recluster    # recompute the layout and the topics from scratch

Reads the accepted-paper lists for 2023-2026 from the public papercopilot/paperlists
mirror (downloaded into data/ on first run) and writes topics.json, papers.json and
extras.json into site/neurips/, site/iclr/, site/icml/ and site/all/, which
site/index.html loads.

The topics come from one clustering of all three venues together, so a topic means the
same thing in every view. Each view is scored against its own earlier years. The 300
topic names and 12 areas were written by hand for that clustering, which ships in
labels/assignments.csv.gz and is reused by default, so the names stay valid. Papers
that are not in that file (for example if the mirror has gained papers since) are
placed in the nearest existing topic. With --recluster the names no longer apply, so
topics are named by their top terms.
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
MIRROR = "https://raw.githubusercontent.com/papercopilot/paperlists/main/{dir}/{dir}{year}.json"
MIRROR_LFS = "https://media.githubusercontent.com/media/papercopilot/paperlists/main/{dir}/{dir}{year}.json"
# file: name of the folder and file prefix in the mirror. status: source label -> Poster, Spotlight or Oral
# (ICLR 2023 called its two upper tiers "notable top 25%" and "notable top 5%").
# official_main: main-track acceptances reported by the program chairs, where the mirror is known to be incomplete.
VENUES = {
    "neurips": dict(name="NeurIPS", file="nips", official_main=7899, tracks=None,          # reported 4 Dec 2026
                    status={"Poster": "Poster", "Spotlight": "Spotlight", "Oral": "Oral"}),
    "iclr": dict(name="ICLR", file="iclr", official_main=None, tracks={"main"},            # the 2026 list also holds workshop papers
                 status={"Poster": "Poster", "Spotlight": "Spotlight", "Oral": "Oral", "Top-25%": "Spotlight", "Top-5%": "Oral"}),
    "icml": dict(name="ICML", file="icml", official_main=None, tracks=None,
                 status={"Poster": "Poster", "Spotlight": "Spotlight", "Oral": "Oral"}),
}
VIEWS = {**{k: [k] for k in VENUES}, "all": list(VENUES)}   # view -> venues it covers
YEARS = [2023, 2024, 2025, 2026]
NEW = 2026
KNN_LIFT = 40               # neighbours used for the "2026 concentration" signal
WAVE_MIN_PAPERS = 6
WAVE_MIN_GROWTH = 1.5       # share of 2026 papers / share of pooled 2023-25 papers
WAVE_MIN_Z = 2.0
# Models fitted on recent papers alone, to find topics with little or no earlier presence.
# column in assignments.csv.gz -> the years the model is fitted on, its number of topics, its file in labels/
RECENT_MODELS = {
    "t26": dict(years=[2026], k=400, file="topics_2026"),
    "t2526": dict(years=[2025, 2026], k=600, file="topics_2025_26"),
}
RECENT_MIN_MATCHED = 6      # matching recent papers a topic needs to be called new or rising


# ----------------------------------------------------------------------------- data
def download(data_dir, venue):
    data_dir.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        f = data_dir / f"{venue['file']}{y}.json"
        if not f.exists():
            url = MIRROR.format(dir=venue["file"], year=y)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, f)
        with open(f, "rb") as fh:
            pointer = fh.read(40).startswith(b"version https://git-lfs")
        if pointer:                                         # the mirror keeps its largest files in Git LFS
            url = MIRROR_LFS.format(dir=venue["file"], year=y)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, f)


def load_papers(data_dir, key):
    venue = VENUES[key]
    rows = []
    for y in YEARS:
        for x in json.load(open(data_dir / f"{venue['file']}{y}.json", encoding="utf-8")):
            status = venue["status"].get(x.get("status"))
            if status is None or (venue["tracks"] and x.get("track") not in venue["tracks"]):
                continue                                    # drop rejected, withdrawn and workshop papers
            rows.append(dict(
                venue=key, year=y, id=str(x.get("id")), title=(x.get("title") or "").strip(),
                abstract=(x.get("abstract") or "").strip(), status=status, track=x.get("track"),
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
    m = df[["venue", "year", "id"]].merge(a, on=["venue", "year", "id"], how="left")
    topic, x, y = m.topic.values.astype(float), m.x.values.astype(float), m.y.values.astype(float)
    recent = {c: m[c].fillna(-1).values.astype(int) if c in m else np.full(len(m), -1) for c in RECENT_MODELS}
    miss = np.isnan(topic)
    if miss.any():
        print(f"{int(miss.sum())} papers are not in {path.name}: placing each in its nearest topic")
        known = ~miss
        cent = normalize(np.vstack([E[known & (topic == t)].mean(0) for t in range(k)]))
        topic[miss] = (E[miss] @ cent.T).argmax(1)
        idx = NearestNeighbors(n_neighbors=5, metric="cosine").fit(E[known]).kneighbors(E[miss], return_distance=False)
        x[miss], y[miss] = x[known][idx].mean(1), y[known][idx].mean(1)
    return topic.astype(int), x, y, recent


def model_recent(papers, X, E, gmean, recent, k):
    """Topics fitted on the papers of the recent years alone, each scored by how many earlier papers match it.

    The recent papers of every venue are clustered on their own (UMAP to 10 dimensions, k-means), so a topic
    can form without any support from earlier years. A paper matches a topic when at least half of its 10
    nearest recent papers belong to it and it sits as close to them as the topic's own papers do (above the
    10th percentile of the members' mean similarity to their 10 nearest recent papers). The same test is
    applied to earlier papers and to the recent papers themselves, so the yearly counts are comparable.
    Returns the topic of each recent paper (-1 for other years), and the yearly paper totals with one record per topic.
    """
    import umap
    yr = papers.year.values
    is_new = np.isin(yr, recent)
    new, old = np.where(is_new)[0], np.where(~is_new)[0]
    print(f"model on {recent}: {len(new)} papers, {k} topics")
    u = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=0).fit_transform(E[new])
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(u)
    nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(E[new])
    d_new, i_new = nn.kneighbors(E[new])
    d_new, i_new = d_new[:, 1:], i_new[:, 1:]               # leave each paper out of its own neighbours
    d_old, i_old = nn.kneighbors(E[old], n_neighbors=10)
    floor = np.array([np.quantile(1 - d_new[lab == c].mean(1), 0.10) for c in range(k)])

    def matched(dist, idx):
        votes = np.zeros((len(idx), k), dtype=np.int16)
        np.add.at(votes, (np.repeat(np.arange(len(idx)), idx.shape[1]), lab[idx].ravel()), 1)
        win = votes.argmax(1)
        ok = (votes.max(1) >= idx.shape[1] / 2) & (1 - dist.mean(1) >= floor[win])
        return np.where(ok, win, -1)

    match = np.full(len(papers), -1)
    match[new], match[old] = matched(d_new, i_new), matched(d_old, i_old)
    N = {y: int((yr == y).sum()) for y in YEARS}
    N_new, N_old = sum(N[y] for y in recent), sum(N[y] for y in YEARS if y not in recent)
    cent = normalize(np.vstack([np.asarray(X[new[lab == c]].mean(0)) for c in range(k)]))
    ones = np.ones(X.shape[1])
    topics = []
    for c in range(k):
        rows = new[lab == c]
        m = [int(((match == c) & (yr == y)).sum()) for y in YEARS]
        now = sum(n for n, y in zip(m, YEARS) if y in recent)
        before = sum(m) - now
        g = ((now + 0.5) / N_new) / ((before + 0.5) / N_old)
        pp = (now + before) / (N_new + N_old)
        z = (now / N_new - before / N_old) / math.sqrt(max(pp * (1 - pp) * (1 / N_new + 1 / N_old), 1e-18))
        if now >= RECENT_MIN_MATCHED and g >= 4 and z >= 3: trend = "new"
        elif now >= RECENT_MIN_MATCHED and g >= 2 and z >= 2: trend = "rising"
        else: trend = "established"
        terms = top_terms(X, rows, gmean, ones, 8)
        near = rows[np.argsort(-np.asarray(X[rows] @ cent[c]).ravel())[:8]]
        topics.append(dict(id=c, n=len(rows), m=m, g=round(g, 2), z=round(z, 2), trend=trend, terms=terms,
                           by_venue={v: int((papers.venue.values[rows] == v).sum()) for v in VENUES},
                           titles=papers.title.iloc[near].tolist()))
    ids = np.full(len(papers), -1)
    ids[new] = lab
    print(f"topics of the {recent} model:", dict(collections.Counter(t["trend"] for t in topics)))
    return ids, dict(years=recent, totals=[N[y] for y in YEARS], topics=topics)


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
        rows = rows[np.abs(E[rows]).sum(1) > 0]              # a paper with no usable text has no direction to compare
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
    ap.add_argument("--view", choices=list(VIEWS), help="build one view only (default: every view)")
    ap.add_argument("--recluster", action="store_true", help="recompute layout and topics from all venues; hand-written names are dropped")
    ap.add_argument("--k", type=int, default=300, help="number of topics with --recluster")
    ap.add_argument("--save-assignments", action="store_true",
                    help="with --recluster: overwrite labels/assignments.csv.gz and the recent-topic files in labels/, "
                         "and write labels/topic_summary.json for naming the topics")
    args = ap.parse_args()
    views = [args.view] if args.view else list(VIEWS)
    needed = list(VENUES) if args.recluster else sorted({v for view in views for v in VIEWS[view]}, key=list(VENUES).index)
    for key in needed:
        download(args.data_dir, VENUES[key])
    papers = pd.concat([load_papers(args.data_dir, key) for key in needed], ignore_index=True)

    fresh = None
    if args.recluster:
        fresh = recluster_all(papers, args)
    for view in views:
        print(f"== {view}")
        build(view, papers[papers.venue.isin(VIEWS[view])].reset_index(drop=True), args, fresh)


def recluster_all(papers, args):
    """One clustering and one layout for every venue together. Returns the assignment table and term-based topic names."""
    global X_VOCAB
    X, X_VOCAB = tfidf(papers)
    gmean = np.asarray(X.mean(0)).ravel() + 1e-9
    E = lsa(X)
    topic, x, y = recluster(E, args.k)
    table = papers[["venue", "year", "id"]].assign(topic=topic, x=np.round(x, 5), y=np.round(y, 5))
    models = {}
    for col, cfg in RECENT_MODELS.items():
        table[col], models[col] = model_recent(papers, X, E, gmean, cfg["years"], cfg["k"])
    ones = np.ones(X.shape[1])
    terms = [top_terms(X, np.where(topic == t)[0], gmean, ones, 12) for t in range(args.k)]
    if args.save_assignments:
        table.to_csv(args.labels / "assignments.csv.gz", index=False)
        cent = normalize(np.vstack([np.asarray(X[topic == t].mean(0)) for t in range(args.k)]))
        summary = []
        for t in range(args.k):
            rows = np.where(topic == t)[0]
            near = rows[np.argsort(-np.asarray(X[rows] @ cent[t]).ravel())[:12]]
            summary.append(dict(id=t, n=len(rows), x=round(float(np.median(x[rows])), 2), y=round(float(np.median(y[rows])), 2),
                                terms=terms[t], titles=papers.title.iloc[near].tolist()))
        (args.labels / "topic_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        for col, cfg in RECENT_MODELS.items():
            (args.labels / f"{cfg['file']}.json").write_text(json.dumps(models[col], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.labels / 'assignments.csv.gz'}, topic_summary.json and the recent-topic files")
    return table, [", ".join(t[:3]) for t in terms], models


def build(key, df, args, fresh=None):
    out_dir = args.out / key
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
    if fresh:
        K = args.k
        m = df[["venue", "year", "id"]].merge(fresh[0], on=["venue", "year", "id"], how="left")
        topic, mx, my = m.topic.values.astype(int), m.x.values, m.y.values
        recent = {c: m[c].values.astype(int) for c in RECENT_MODELS}
        area_names, area_of = ["All topics"], [0] * K
        label, models, names = fresh[1], fresh[2], {c: {} for c in RECENT_MODELS}
    else:
        tl = json.loads((args.labels / "topic_labels.json").read_text(encoding="utf-8"))
        area_names, K = tl["areas"], len(tl["topics"])
        label = [t["label"] for t in tl["topics"]]
        area_of = [t["area"] for t in tl["topics"]]
        topic, mx, my, recent = reuse_assignments(df, E_all, args.labels / "assignments.csv.gz", K)
        models, names = {}, {}
        for col, cfg in RECENT_MODELS.items():
            models[col] = json.loads((args.labels / f"{cfg['file']}.json").read_text(encoding="utf-8"))
            try:
                names[col] = json.loads((args.labels / f"{cfg['file']}_labels.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                names[col] = {}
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

    # ---- paper signals (2026 papers only)
    d = df[new].copy().reset_index(drop=True)
    for col in RECENT_MODELS:
        d[col] = recent[col][new]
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
    has_aff = bool(d.insts.map(len).gt(0).mean() > 0.5)     # the mirror has no institutions for some recent lists
    if not has_aff:
        print("no institutions in the 2026 list: institution measures are left out")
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
            front=round(float(sub.front.mean()), 3) if has_aff else None,
            fsplit=[round(float(sub.front_ind.mean()), 3), round(float(sub.front_aca.mean()), 3)] if has_aff else None,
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
        if ninst >= 5 or not has_aff:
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
    out_dir.mkdir(parents=True, exist_ok=True)
    write_lines(out_dir / "topics.json", topics)
    st = {"Poster": 0, "Spotlight": 1, "Oral": 2}
    tr = {"main": 0, "Evaluations & Datasets": 1, "Position": 2}
    vi = {v: i for i, v in enumerate(VENUES)}
    papers = []
    for i, r in enumerate(d.itertuples()):
        au = [a.strip() for a in r.author.split(";") if a.strip()]
        papers.append([int(XY[i, 0]), int(XY[i, 1]), int(r.topic), st[r.status], tr.get(r.track, 0), int(round(r.nov)), int(round(r.crowd)),
                       round(float(r.lift), 2), 2 * int(r.front_ind) + int(r.front_aca), int(pocket_of[i]), r.title,
                       (au[0] if au else "") + (f" +{len(au) - 1}" if len(au) > 1 else ""),
                       "; ".join(r.insts[:3]) + (f" +{len(r.insts) - 3}" if len(r.insts) > 3 else ""),
                       r.id, r.site.rsplit("/", 1)[-1], whole(r.n_ind), whole(r.n_cls), vi[r.venue], int(r.t26), int(r.t2526)])
    write_lines(out_dir / "papers.json", papers)
    k = d[d.n_cls > 0]
    overall = dict(hl=int((d.status != "Poster").sum()), oral=int((d.status == "Oral").sum()), spot=int((d.status == "Spotlight").sum()))
    if has_aff:
        overall.update(front=round(float(d.front.mean()), 3), fsplit=[round(float(d.front_ind.mean()), 3), round(float(d.front_aca.mean()), 3)],
                       indau=round(float(k.indfrac.mean()), 3), split=mix_of(k.mix))
    by_venue = {VENUES[v]["name"]: int((d.venue == v).sum()) for v in VIEWS[key]}
    meta = dict(kind="meta", view=key, name=" + ".join(by_venue), venues=[VENUES[v]["name"] for v in VENUES], by_venue=by_venue,
                n=N, areas=area_names, has_aff=has_aff, k=K, n_all=dict(zip(YEARS, models["t26"]["totals"])),
                models={c: dict(years=m["years"], k=len(m["topics"]), g_median=round(float(np.median([t["g"] for t in m["topics"]])), 2))
                        for c, m in models.items()},
                official_main_2026=VENUES[key]["official_main"] if key in VENUES else None, sample_main_2026=int((d.track == "main").sum()),
                q75=q75, exp26=round(expected, 4), nov_crowd_r=round(float(np.corrcoef(d.nov, d.crowd)[0, 1]), 2), overall=overall)
    extras = [meta] + [dict(kind="pocket", id=i, label=p["label"], n=p["n"], ninst=p["ninst"], hl=p["hl"], topic=p["topic"], terms=p["terms"],
                            n_by_year=p["n_by_year"], trend=p["trend"], growth=p["growth"], z=p["z"],
                            cx=int(np.median(XY[p["members"], 0])), cy=int(np.median(XY[p["members"], 1]))) for i, p in enumerate(pockets)] + terms
    for col, model in models.items():                       # recent-model topics with 2026 papers in this view
        ids = d[col].values
        in_view = np.bincount(ids[ids >= 0], minlength=len(model["topics"]))
        for t in model["topics"]:
            if in_view[t["id"]]:
                rows = np.where(ids == t["id"])[0]
                extras.append(dict(kind=col, id=t["id"], label=names[col].get(str(t["id"]), ", ".join(t["terms"][:3])),
                                   n=int(in_view[t["id"]]), n_all=t["n"], m=t["m"], g=t["g"], z=t["z"], trend=t["trend"], terms=t["terms"][:6],
                                   by_venue={VENUES[v]["name"]: c for v, c in t["by_venue"].items()},
                                   topic=int(np.bincount(d.topic.values[rows]).argmax()),
                                   cx=int(np.median(XY[rows, 0])), cy=int(np.median(XY[rows, 1]))))
    write_lines(out_dir / "extras.json", extras)
    print(f"wrote {len(papers)} papers, {len(topics)} topics, {len(pockets)} new waves, {len(terms)} rising terms to {out_dir}")


if __name__ == "__main__":
    main()
