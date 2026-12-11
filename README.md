# NeurIPS · ICLR · ICML 2026 topic map

An interactive map of NeurIPS, ICLR and ICML 2026 accepted papers in 300 shared topics, viewable for all three
venues together or one at a time, each view scored against its own 2023–25 papers. A second model fitted on 2026
papers alone lists the topics that had little or no presence before 2026; the Topics tab filters to them.

![Topic map (earlier NeurIPS-only version) showing paper clusters, a paper tooltip, and the topic comparison table](docs/images/topic-map-preview.png)

*Example view: explore paper clusters on the left and compare topics on the right.*

## View the map

The page loads its data with `fetch`, so it needs a local web server (opening `index.html` directly from disk will not work).

```
cd site
python -m http.server 8000
```

Then open http://localhost:8000. It opens on all three venues; the switcher beside the title (or `?view=neurips`,
`?view=iclr`, `?view=icml`) shows one venue. The page loads two fonts from Google Fonts; without a connection it falls back to system fonts.

Check the box beside a topic name to save it to **Interests**. That tab uses the same sortable metrics table and area filter as Topics. Selections are saved in your browser; click a topic row to open its papers and highlight them on the map.

## Host it online

`site/` is a plain static site: `index.html` plus three JSON files for each of the four views (`all/`, `neurips/`,
`iclr/`, `icml/`), about 8 MB in total, with no server-side code. The JSON files are generated, so run the build first.
Upload the contents of `site/` to any static host and it works the same as it does locally.

- **GitHub Pages**: put the contents of `site/` in a repository (root or `docs/`), then enable Pages for that folder.
- **Netlify or Cloudflare Pages**: create a site from the `site/` folder (drag and drop, or point the build output at it; there is no build command).
- **Your own server**: serve the folder with nginx, Caddy or `python -m http.server`.

Keep `index.html` beside the four view folders, because the page loads the JSON by relative path. The data holds
paper titles, author names and institutions taken from the public conference listings via the papercopilot mirror;
credit both if you publish it.

## Rebuild the data

```
pip install -r requirements.txt
python build_map.py
```

This downloads the paper lists of the three venues for 2023–2026 (about 470 MB, because the ICLR lists include
rejected submissions) from the public [papercopilot/paperlists](https://github.com/papercopilot/paperlists) mirror
into `data/`, then writes `topics.json`, `papers.json` and `extras.json` for each view under `site/`. It takes about
seven minutes after the download. `python build_map.py --view neurips` builds one view (`neurips`, `iclr`, `icml` or
`all`) and downloads only what that view needs.

To use a different copy of the lists, put `nips2023.json` … `icml2026.json` in a folder and pass `--data-dir`.

### Topics and names

The topics come from one clustering of all three venues together, so a topic means the same thing in every view.
The 300 topic names and the 12 areas were written by hand for that clustering. It is stored in
`labels/assignments.csv.gz` (topic, map position and recent-model topics for each of the 47,398 papers) and is reused by
default, so the names stay valid. If the mirror has gained papers since 11 December 2026, each new paper is placed
in its nearest existing topic and near its closest neighbours on the map; it gets no recent-model topic.

`python build_map.py --recluster` recomputes the layout (UMAP), the topics (k-means, `--k` topics) and the two
recent-year models (`RECENT_MODELS` in `build_map.py`) from scratch. It needs `umap-learn` and about fifteen more minutes. The hand-written names no longer
apply, so topics are named by their three most distinctive terms and all sit in one area. Add `--save-assignments`
to overwrite the files in `labels/` and to write `labels/topic_summary.json` (terms and sample titles per topic) for
writing new names. Results can differ between versions of UMAP and scikit-learn.

## Files

| Path | What it is |
|---|---|
| `site/index.html` | The page: map, landscape chart, tables. No build step. |
| `site/*.json` | Data the page loads. Written by `build_map.py`. |
| `build_map.py` | The whole pipeline, in one file. |
| `labels/assignments.csv.gz` | Topic, map coordinates and recent-model topics per paper (venue, year, id, topic, x, y, t26, t2526). |
| `labels/topic_labels.json` | Hand-written topic names and areas. |
| `labels/topics_2026.json` | The 2026-only topics: size, matching papers per year, growth, terms, sample titles. |
| `labels/topics_2026_labels.json` | Hand-written names for the 2026-only topics flagged new or rising. |
| `labels/topics_2025_26.json`, `labels/topics_2025_26_labels.json` | The same for the model fitted on 2025 and 2026 papers together; names cover the topics flagged new. |
| `labels/pocket_labels.json` | Names for the "new wave" groups (no longer shown on the page). |

## Method in brief

- **Views**: every measure below is computed inside one view (one venue, or all three pooled) against that view's
  own 2023–25 papers. Only the topics, the layout and the recent-model topics are shared.
- **Text space**: TF-IDF of title (×3) and abstract over all four years, reduced to 300 dimensions with truncated SVD.
  Frequent terms spread evenly over topics (writing-style words) are removed before the paper signals are computed.
- **Topics**: UMAP to 10 dimensions, k-means with 300 clusters, on all venues and years together. Map positions are
  a separate 2-D UMAP. At 300 the clusters are still stable between k-means runs (median best-match Jaccard about
  0.9); at 500 and above stability drops and many topics have fewer than six 2026 papers per venue.
- **New in 2026, Rising in 2026** (filters in the Topics tab): a second model on the 2026 papers of all venues alone (UMAP to 10 dimensions, k-means with 400
  clusters), so a topic can form without earlier support. A paper matches a topic when at least half of its 10
  nearest 2026 papers belong to it and its mean similarity to them is above the 10th percentile of that measure for
  the topic's own papers. The test is applied to 2023–25 papers and, leaving each paper out of its own neighbours,
  to 2026 papers. Growth is the 2026 share of matching papers over the pooled 2023–25 share. **New**: at least 4×
  with z ≥ 3; **Rising**: at least 2× with z ≥ 2; both need 6 matching 2026 papers. The typical topic reads about
  1.3× because the topics are defined by 2026 papers.
- **Share change**: a topic's share of 2026 papers divided by its 2024–25 average share, with a two-proportion z-score.
- **Status**: hot (≥ top-quartile size, ≥ 1.3×, z ≥ 2), emerging (smaller, ≥ 1.4×, z ≥ 1.5), cooling (≤ 0.7×, z ≤ −2), else steady.
- **Novelty**: mean cosine distance to the 10 nearest 2023–25 papers, as a percentile among 2026 papers.
- **Crowding**: mean cosine similarity to the 10 nearest 2026 papers, as a percentile.
- **2026 concentration**: share of 2026 papers among the 40 nearest neighbours, divided by the expected share.
- **New in 2025–26** (filter in the Topics tab): the same method with a model fitted on the 2025 and 2026 papers together (600 clusters) and 2023–24 as the earlier period. It lists the topics flagged new; rows still show 2026 papers.
- **New waves** (still written to `extras.json`, no longer shown on the page): cluster all four years together within each topic using average-linkage cosine clustering (distance threshold 0.62). Keep clusters with at least 6 papers in 2026 that have either no earlier papers (**New**) or at least 1.5× their pooled 2023–25 share with a two-proportion z-score ≥ 2 (**Growing**). The panel shows counts for each year and filters for both types. “New” means absent from the earlier NeurIPS sample.
- **Industry share of authors**: fraction of a paper's authors listing a company, by keyword rules in `build_map.py`.
- **Frontier labs**: share of papers with at least one author from a shortlist of industry labs (`FRONTIER`) or universities (`FRONTIER_ACADEMIC`) in `build_map.py`. Both lists are editorial; edit them and rebuild.

## Limits

- For NeurIPS 2026 the mirror held 5,681 of the 7,899 main-track papers when this was built; counts are within that sample.
- No citation counts exist in the source for 2025 or 2026 papers.
- Similarity is word-based, not from a neural embedding model.
- The mirror has no institutions for ICLR 2026 or ICML 2026, so the Industry and Frontier columns and the
  institution measures appear in the NeurIPS view only. It lists no spotlights for ICLR 2026 and no orals for ICML 2026.
- Only NeurIPS, ICLR and ICML are covered.
