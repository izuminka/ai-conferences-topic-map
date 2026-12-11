# NeurIPS 2026 topic map

An interactive map of NeurIPS 2026 accepted papers in 150 topics, each scored against NeurIPS 2023–25.

![NeurIPS 2026 topic map showing paper clusters, a paper tooltip, and the topic comparison table](docs/images/topic-map-preview.png)

*Example view: explore paper clusters on the left and compare topics on the right.*

## View the map

The page loads its data with `fetch`, so it needs a local web server (opening `index.html` directly from disk will not work).

```
cd site
python -m http.server 8000
```

Then open http://localhost:8000. The page loads two fonts from Google Fonts; without a connection it falls back to system fonts.

Check the box beside a topic name to save it to **Interests**. That tab uses the same sortable metrics table and area filter as Topics. Selections are saved in your browser; click a topic row to open its papers and highlight them on the map.

## Host it online

`site/` is a plain static site: `index.html` plus three JSON files, about 1.6 MB in total, with no server-side code.
Upload the contents of `site/` to any static host and it works the same as it does locally.

- **GitHub Pages**: put the four files in a repository (root or `docs/`), then enable Pages for that folder.
- **Netlify or Cloudflare Pages**: create a site from the `site/` folder (drag and drop, or point the build output at it; there is no build command).
- **Your own server**: serve the folder with nginx, Caddy or `python -m http.server`.

Keep the four files in the same folder, because the page loads the JSON by relative path. The data holds paper titles,
author names and institutions taken from the public NeurIPS listings via the papercopilot mirror; credit both if you
publish it.

## Rebuild the data

```
pip install -r requirements.txt
python build_map.py
```

This downloads the accepted-paper lists for 2023–2026 (about 110 MB) from the public
[papercopilot/paperlists](https://github.com/papercopilot/paperlists) mirror into `data/`, then rewrites
`site/topics.json`, `site/papers.json` and `site/extras.json`. It takes about a minute after the download.

To use a different copy of the lists, put `nips2023.json` … `nips2026.json` in a folder and pass `--data-dir`.

### Topics and names

The topic names and the 12 areas were written by hand for one clustering. That clustering is stored in
`labels/assignments.csv.gz` (topic and map position for each of the 20,351 papers) and is reused by default, so the
names stay valid. If the mirror has gained papers since 11 December 2026, each new paper is placed in its nearest
existing topic and near its closest neighbours on the map.

`python build_map.py --recluster` recomputes the layout (UMAP) and the topics (k-means, `--k` topics) from scratch.
It needs `umap-learn` and a few minutes. The hand-written names no longer apply, so topics are named by their three
most distinctive terms and all sit in one area. Results can differ between versions of UMAP and scikit-learn.

## Files

| Path | What it is |
|---|---|
| `site/index.html` | The page: map, landscape chart, tables. No build step. |
| `site/*.json` | Data the page loads. Written by `build_map.py`. |
| `build_map.py` | The whole pipeline, in one file. |
| `labels/assignments.csv.gz` | Topic and map coordinates per paper (year, id, topic, x, y). |
| `labels/topic_labels.json` | Hand-written topic names and areas. |
| `labels/pocket_labels.json` | Hand-written names for the "new wave" groups, keyed by their top three terms. |

## Method in brief

- **Text space**: TF-IDF of title (×3) and abstract over all four years, reduced to 300 dimensions with truncated SVD.
  Frequent terms spread evenly over topics (writing-style words) are removed before the paper signals are computed.
- **Topics**: UMAP to 10 dimensions, k-means with 150 clusters. Map positions are a separate 2-D UMAP.
- **Share change**: a topic's share of 2026 papers divided by its 2024–25 average share, with a two-proportion z-score.
- **Status**: hot (≥ top-quartile size, ≥ 1.3×, z ≥ 2), emerging (smaller, ≥ 1.4×, z ≥ 1.5), cooling (≤ 0.7×, z ≤ −2), else steady.
- **Novelty**: mean cosine distance to the 10 nearest 2023–25 papers, as a percentile among 2026 papers.
- **Crowding**: mean cosine similarity to the 10 nearest 2026 papers, as a percentile.
- **2026 concentration**: share of 2026 papers among the 40 nearest neighbours, divided by the expected share.
- **New waves**: cluster all four years together within each topic using average-linkage cosine clustering (distance threshold 0.62). Keep clusters with at least 6 papers in 2026 that have either no earlier papers (**New**) or at least 1.5× their pooled 2023–25 share with a two-proportion z-score ≥ 2 (**Growing**). The panel shows counts for each year and filters for both types. “New” means absent from the earlier NeurIPS sample.
- **Industry share of authors**: fraction of a paper's authors listing a company, by keyword rules in `build_map.py`.
- **Frontier labs**: share of papers with at least one author from a shortlist of industry labs (`FRONTIER`) or universities (`FRONTIER_ACADEMIC`) in `build_map.py`. Both lists are editorial; edit them and rebuild.

## Limits

- The mirror held 5,681 of the 7,899 main-track papers when this was built; counts are within that sample.
- No citation counts exist in the source for 2025 or 2026 papers.
- Similarity is word-based, not from a neural embedding model.
- Only NeurIPS is covered.
