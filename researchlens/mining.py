"""Search by words and by embeddings, citation mining and transparent recommendations."""
from __future__ import annotations

from collections import Counter
import math
import re
import shlex

import numpy as np
import networkx as nx
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from researchlens import embedding
from researchlens.catalog import title_key
from researchlens.ltr import COUPLING_SIGNALS

TOKEN = re.compile(r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b")
RECOMMEND_METHODS = ("ltr", "walk", "cocitation", "coupling", "fusion", "hybrid", "ppr", "content", "popular")
PPR_METHODS = ("ltr", "fusion", "hybrid", "ppr")  # personalized PageRank is the slow step; only these read it
SEARCH_METHODS = ("bm25_embedding", "embedding", "bm25", "tfidf", "pagerank")
RRF_K = 60
HALF_LIFE = 2  # years after which a citing paper counts half as much in the walk, chosen by scripts/evaluate_walks.py
DEPTH = 100  # search by embedding keeps this many papers closest to the query; the merged search, this many per list


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def unit(values):
    x = np.asarray(values, dtype=float)
    m = x.max(initial=0)
    return x / m if m > 0 else np.zeros_like(x)


def contains(text, term):
    """Whole-word match of term in text; a space in term matches any whitespace."""
    pattern = r"(?<!\w)" + re.escape(term).replace(r"\ ", r"\s+") + r"(?!\w)"
    return re.search(pattern, text) is not None


def query_parts(query):
    """Quoted phrases, -exclusions and OR terms. Unquoted terms use OR semantics."""
    try:
        parts = shlex.split(query)
    except ValueError as exc:
        raise ValueError("Close the quotation marks in your query.") from exc
    positive = []
    excluded = []
    phrases = []
    for p in parts:
        if p in {"AND", "OR"}:
            continue
        if p.startswith("-") and len(p) > 1:
            excluded.append(p[1:].lower())
        else:
            positive.append(p)
            if " " in p:
                phrases.append(p.lower())
    and_mode = any(part == "AND" for part in parts)
    return " ".join(positive), excluded, phrases, and_mode


def graph_metrics(graph):
    if not graph:
        return {}, {}, {}, {}
    pagerank = nx.pagerank(graph, alpha=0.85, max_iter=300, tol=1e-10)
    ids = list(graph)
    a = nx.to_scipy_sparse_array(graph, nodelist=ids, dtype=float, format="csr")
    # Nonnegative power iteration avoids arbitrary signs from singular vectors.
    authority = np.ones(len(ids)) / math.sqrt(len(ids))
    for _ in range(200):
        h = np.asarray(a @ authority).ravel()
        h = h / (np.linalg.norm(h) or 1)
        new = np.asarray(a.T @ h).ravel()
        new = new / (np.linalg.norm(new) or 1)
        converged = np.linalg.norm(new - authority) < 1e-9
        authority = new
        hub = h
        if converged:
            break
    authority = authority / (authority.sum() or 1)
    hub = hub / (hub.sum() or 1)
    if graph.number_of_edges():
        groups = nx.community.louvain_communities(graph.to_undirected(), seed=42)
    else:
        groups = [{i} for i in ids]
    groups = sorted(groups, key=lambda c: (-len(c), min(c)))
    communities = {pid: i for i, g in enumerate(groups) for pid in g}
    return pagerank, dict(zip(ids, authority)), dict(zip(ids, hub)), communities


def eligible_ranking(scores, eligible):
    """Indices of eligible papers from best to worst score; ties keep corpus order."""
    return [i for i in np.argsort(-scores, kind="stable") if eligible[i]]


def co_citation_ranking(cociting):
    """Candidate ids cited together with a saved paper by the most papers first, ties broken by id."""
    return sorted(cociting, key=lambda pid: (-len(cociting[pid]), pid))


def rank_positions(order):
    """Map each item of an ordered sequence to its 1-based rank."""
    return {item: rank for rank, item in enumerate(order, start=1)}


def reciprocal_rank_fusion(rankings, size):
    """Sum 1 / (RRF_K + rank) over the rankings that hold each index, scaled so the best is 1 as MMR expects."""
    fused = np.zeros(size)
    for ranking in rankings:
        for i, rank in ranking.items():
            fused[i] += 1 / (RRF_K + rank)
    return unit(fused)


def plural(n, word):
    return f"{n} {word}{'s' * (n != 1)}"


def ltr_reason(score, row):
    """The model's score and the signals a reader can check. The score is not a calibrated probability."""
    signal = dict(zip(COUPLING_SIGNALS, row))
    cociting = round(math.expm1(signal["cocitation"]))  # the signal is log(1 + count)
    cited_by_saved, cites_saved = int(signal["cited_by_saved"]), int(signal["cites_saved"])
    parts = [f"cited together with a saved paper by {plural(cociting, 'paper')}"] if cociting else []
    if cited_by_saved:
        parts.append(f"cited by {plural(cited_by_saved, 'saved paper')}")
    if cites_saved:
        parts.append(f"cites {plural(cites_saved, 'saved paper')}")
    if not (cociting or cited_by_saved or cites_saved):  # no graph evidence: show what the score rests on instead
        shared = round(math.expm1(signal["shared_references"]))
        if shared and not signal.get("bibliographic_coupling"):
            parts.append(f"shares references with the saved papers {plural(shared, 'time')}")
        parts.append(f"title and abstract similarity {signal['content']:.2f} of the best")
    parts.append(f"{plural(int(signal['age']), 'year')} old")
    return f"Learning to rank score {score:.2f}. Signals: " + ", ".join(parts) + "."


class MiningEngine:
    def __init__(self, papers, vectors=None):
        """vectors holds one unit vector per paper, in the same order, from researchlens.embedding; without it the
        search by embedding is unavailable."""
        if not papers:
            raise ValueError("At least one paper is required.")
        if vectors is not None and len(vectors) != len(papers):
            raise ValueError("Give one vector per paper.")
        self.vectors = vectors
        self.papers = papers
        self.ids = [p["id"] for p in papers]
        self.pos = {pid: i for i, pid in enumerate(self.ids)}
        if len(self.pos) != len(papers):
            raise ValueError("Paper IDs must be unique.")
        self.by_id = {p["id"]: p for p in papers}
        self.texts = [p["title"] + " " + (p.get("abstract") or "") for p in papers]
        weighted = [p["title"] + " " + p["title"] + " " + (p.get("abstract") or "") for p in papers]
        self.vectorizer = CountVectorizer(analyzer=tokens, max_features=60000)
        if not any(tokens(text) for text in weighted):
            raise ValueError("Corpus must contain indexable words.")
        self.counts = self.vectorizer.fit_transform(weighted).tocsr()
        self.transformer = TfidfTransformer(sublinear_tf=True)
        self.tfidf = self.transformer.fit_transform(self.counts).tocsr()
        df = np.asarray((self.counts > 0).sum(axis=0)).ravel()
        n = len(papers)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        self.length = np.asarray(self.counts.sum(axis=1)).ravel()
        self.avg_length = self.length.mean() or 1
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.ids)
        self.graph.add_edges_from(
            (p["id"], r) for p in papers for r in p.get("references", []) if r in self.pos and r != p["id"]
        )
        self.pagerank, self.authority, self.hubs, self.communities = graph_metrics(self.graph)
        edges = [(self.pos[a], self.pos[b]) for a, b in self.graph.edges]
        rows, cols = zip(*edges) if edges else ((), ())
        self.links = sp.csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))  # links[q, c]: q cites c
        self.incoming = np.asarray(self.links.sum(axis=0)).ravel()
        self.outgoing = np.asarray(self.links.sum(axis=1)).ravel()
        self.transition = normalize(self.links, norm="l1").T.tocsr()
        self.dangling = self.outgoing == 0
        ref_ids = {}
        columns, offsets = [], [0]
        for paper in papers:
            columns.extend(ref_ids.setdefault(ref, len(ref_ids)) for ref in dict.fromkeys(paper.get("references", []))
                           if ref != paper["id"])
            offsets.append(len(columns))
        self.reference_vectors = normalize(sp.csr_matrix(
            (np.ones(len(columns)), columns, offsets), shape=(n, len(ref_ids)))) if ref_ids else None
        self.reference_postings = self.reference_vectors.T.tocsr() if ref_ids else None
        self.years = np.array([p.get("year") or 0 for p in papers], dtype=float)
        known_years = self.years[self.years > 0]
        self.years[self.years == 0] = float(np.median(known_years)) if len(known_years) else 0.0
        self.pr = np.array([self.pagerank[pid] for pid in self.ids])
        self.features = self.vectorizer.get_feature_names_out()

    def lexical_scores(self, query, method="bm25"):
        q = self.vectorizer.transform([query])
        columns = q.indices
        if not len(columns):
            return np.zeros(len(self.ids))
        if method == "tfidf":
            return np.asarray((self.tfidf @ self.transformer.transform(q).T).toarray()).ravel()
        tf = self.counts[:, columns].toarray()
        norm = 1.5 * (1 - 0.75 + 0.75 * self.length / self.avg_length)
        return (self.idf[columns] * tf * 2.5 / (tf + norm[:, None])).sum(axis=1)

    def search(self, query="", method="bm25", year_min=None, year_max=None, topic=None, venue=None,
               open_access=False, offset=0, limit=20, author=None, syntax=True, one_per_title=False):
        """Papers for the query, best first. With syntax, quotes mark a phrase, a leading minus excludes a word and AND
        asks for every word; a question in plain words is searched with syntax=False. The words of the query must
        occur in a paper, except in the search by embedding, which keeps the papers closest to the query in meaning.
        The merged search fuses that list with the BM25 list by reciprocal rank fusion. With one_per_title, a paper
        whose title a better ranked paper already has is left out and counted in that paper's same_title, since
        the corpus holds books, chapters and encyclopedia entries that share short titles such as Information
        Retrieval."""
        if method not in SEARCH_METHODS:
            raise ValueError("Unknown ranking method")
        if "embedding" in method and self.vectors is None:
            raise ValueError("Search by embedding is unavailable")
        clean, excluded, phrases, and_mode = query_parts(query) if syntax else (query.strip(), [], [], False)
        lexical = self.lexical_scores(clean, "tfidf" if method == "tfidf" else "bm25")
        meaning = self.vectors @ embedding.embed([clean])[0] if "embedding" in method and clean else None
        score = lexical.copy()
        if method == "pagerank" or not query.strip():
            score = self.pr.copy()
        wanted = set(tokens(clean))
        indices = []
        for i, p in enumerate(self.papers):
            text = self.texts[i].lower()
            if clean and meaning is None and (not wanted or lexical[i] <= 0):
                continue
            if any(not contains(text, x) for x in phrases) or any(contains(text, x) for x in excluded):
                continue
            if and_mode and not wanted.issubset(set(tokens(text))):
                continue
            year = p.get("year") or 0
            if year_min is not None and year < year_min:
                continue
            if year_max is not None and year > year_max:
                continue
            if topic and topic not in p.get("topics", []) and topic != p.get("collection_topic"):
                continue
            if venue and p.get("venue") != venue:
                continue
            if author and author not in p.get("authors", []):
                continue
            if open_access and not p.get("open_access"):
                continue
            indices.append(i)
        if meaning is not None:
            closest = sorted(indices, key=lambda i: (-meaning[i], self.ids[i]))[:DEPTH]
            score = meaning
            if method == "bm25_embedding":
                by_words = sorted((i for i in indices if lexical[i] > 0), key=lambda i: (-lexical[i], self.ids[i]))
                lists = [rank_positions(closest), rank_positions(by_words[:DEPTH])]
                score = reciprocal_rank_fusion(lists, len(self.ids))
                closest = sorted(set(lists[0]) | set(lists[1]))
            indices = closest
        indices.sort(key=lambda i: (-score[i], self.ids[i]))
        same_title = dict.fromkeys(indices, 0)
        if one_per_title:
            best = {}
            for i in indices:
                key = title_key(self.papers[i]["title"])
                if key in best:
                    same_title[best[key]] += 1
                else:
                    best[key] = i
            indices = list(best.values())
        items = [dict(self.summary(i, float(score[i]), float(lexical[i])), same_title=same_title[i])
                 for i in indices[offset:offset + limit]]
        result = {"total": len(indices), "items": items}
        if one_per_title and method != "pagerank":
            terms = set(re.findall(r"\w+", clean.lower())) - ENGLISH_STOP_WORDS
            if terms:  # a short query too, so a word no paper holds is not shown as close matches by meaning
                required = math.ceil(len(terms) * 2 / 3)

                def close_match(i):
                    words = set(re.findall(r"\w+", self.texts[i].lower()))
                    matched = sum(term in words or (len(term) >= 5 and any(w.startswith(term) for w in words))
                                  for term in terms)
                    return matched >= required

                result["has_close_matches"] = any(close_match(i) for i in indices)
        return result

    def summary(self, i, score=None, lexical=None):
        p = self.papers[i]
        fields = ("id", "title", "abstract", "authors", "year", "venue", "topics", "collection_topic",
                  "citations", "source", "url", "open_access")
        result = {k: p.get(k) for k in fields}
        result.update(
            pagerank=float(self.pr[i]),
            authority=float(self.authority[p["id"]]),
            community=self.communities[p["id"]],
            local_citations=self.graph.in_degree(p["id"]),
        )
        if score is not None:
            result["score"] = score
        if lexical is not None:
            result["lexical_score"] = lexical
        return result

    def keywords(self, pid, n=8):
        row = self.tfidf.getrow(self.pos[pid])
        order = np.argsort(-row.data)[:n]
        return [{"term": str(self.features[row.indices[i]]), "weight": round(float(row.data[i]), 4)} for i in order]

    def cociting_papers(self, seeds):
        """Map each candidate to the papers that cite it together with a saved paper, one entry per citing paper,
        with the saved paper it shares (the first by id when it cites several)."""
        saved = set(seeds)
        citing_papers = {source for seed in saved for source in self.graph.predecessors(seed)}
        cociting = {}
        for source in sorted(citing_papers):
            references = set(self.graph.successors(source))
            shared_seed = min(references & saved)
            for candidate in references - saved:
                cociting.setdefault(candidate, []).append({"paper_id": source, "seed_id": shared_seed})
        return cociting

    def walk_scores(self, seeds, half_life=HALF_LIFE):
        """P3 with a time weight. Two uniform random steps: from a saved paper to a paper that cites it, then to a
        paper that this one cites. A citing paper counts half as much for every half_life years before the newest
        paper of the corpus, so recent citing papers count most."""
        start = np.zeros(len(self.ids))
        start[[self.pos[s] for s in seeds]] = 1
        cited_by = np.maximum(self.incoming, 1)
        references = np.maximum(self.outgoing, 1)
        citing = (self.links @ (start / cited_by)) * 0.5 ** ((self.years.max() - self.years) / half_life)
        return self.links.T @ (citing / references)

    def content_scores(self, seeds, eligible):
        """TF-IDF cosine to the mean of the saved papers, scaled so the best candidate that is not saved scores 1."""
        profile = normalize(np.asarray(self.tfidf[[self.pos[s] for s in seeds]].mean(axis=0)))
        content = np.asarray(self.tfidf @ profile.T).ravel()
        return content / (content[eligible].max(initial=0) or 1)

    def ppr_scores(self, seeds, eligible):
        """Personalized PageRank that restarts at the saved papers, scaled so the best candidate that is not saved
        scores 1."""
        n = len(self.ids)
        restart = np.zeros(n)
        restart[[self.pos[s] for s in seeds]] = 1
        restart /= restart.sum()
        graph = np.full(n, 1 / n)
        for _ in range(300):
            previous = graph
            graph = 0.85 * (self.transition @ previous) + (0.85 * previous[self.dangling].sum() + 0.15) * restart
            if np.abs(graph - previous).sum() < n * 1e-9:
                return graph / (graph[eligible].max(initial=0) or 1)
        raise nx.PowerIterationFailedConvergence(300)

    def coupling_scores(self, seeds):
        """Maximum cosine between a paper's binary reference vector and any saved paper's vector."""
        scores = np.zeros(len(self.ids))
        if self.reference_vectors is not None:
            for seed in set(seeds):
                matches = self.reference_vectors.getrow(self.pos[seed]) @ self.reference_postings
                np.maximum.at(scores, matches.indices, matches.data)
        scores[[self.pos[seed] for seed in seeds]] = 0
        return scores.clip(max=1)

    def coupling_evidence(self, pid, seeds):
        refs = set(self.by_id[pid].get("references", [])) - {pid}
        best_score, best_seed, best_shared = 0.0, None, set()
        for seed in sorted(seeds):
            saved = set(self.by_id[seed].get("references", [])) - {seed}
            shared = refs & saved
            if shared:
                score = len(shared) / math.sqrt(len(refs) * len(saved))
                if score > best_score:
                    best_score, best_seed, best_shared = score, seed, shared
        if best_seed is None:
            return None
        community = self.communities[pid]
        return dict(score=best_score, seed_id=best_seed, seed_title=self.by_id[best_seed]["title"],
                    shared_count=len(best_shared),
                    shared_references=[dict(id=ref, title=self.by_id.get(ref, {}).get("title"))
                                       for ref in sorted(best_shared, key=lambda ref: (ref not in self.pos, ref))[:5]],
                    shared_community=community if community == self.communities[best_seed] else None)

    def base_scores(self, seeds):
        """What learning to rank reads: content similarity, personalized PageRank, the walk score and the papers that
        cite each candidate together with a saved paper."""
        eligible = np.ones(len(self.ids), dtype=bool)
        eligible[[self.pos[seed] for seed in seeds]] = False
        return (self.content_scores(seeds, eligible), self.ppr_scores(seeds, eligible), self.walk_scores(seeds),
                self.cociting_papers(seeds))

    def mmr_select(self, ranking, scores, limit, diversity):
        """Greedy MMR over the top 150 of a ranking: (1 - diversity) * score - diversity * TF-IDF similarity to the
        papers picked before. Scores are divided by the best one first, so the weight means the same for every
        method."""
        pool = list(ranking[:max(150, limit)])
        if diversity == 0 or not pool:
            return pool[:limit]
        relevance = scores / (scores[pool[0]] or 1)
        selected = []
        while pool and len(selected) < limit:
            if selected:
                similarity = self.tfidf[pool] @ self.tfidf[selected].T
                redundancy = np.asarray(similarity.max(axis=1).toarray()).ravel()
            else:
                redundancy = np.zeros(len(pool))
            mmr = (1 - diversity) * relevance[pool] - diversity * redundancy
            selected.append(pool.pop(int(np.argmax(mmr))))
        return selected

    def with_titles(self, cociting):
        """The citing papers, newest first, with their titles and the title of the saved paper they cite."""
        newest = sorted(cociting, key=lambda c: (-self.years[self.pos[c["paper_id"]]], c["paper_id"]))
        return [dict(c, paper_title=self.by_id[c["paper_id"]]["title"], seed_title=self.by_id[c["seed_id"]]["title"])
                for c in newest]

    def recommend(self, seeds, limit=12, method="walk", diversity=0.0, ltr=None):
        """The best `limit` papers for a library of saved papers, each with the reason for its rank. diversity above
        zero reranks the best 150 with MMR. ltr is a trained researchlens.ltr.LTRModel, which the "ltr" method needs."""
        seeds = list(dict.fromkeys(seeds))
        if method not in RECOMMEND_METHODS:
            raise ValueError("Unknown recommendation method")
        if method == "ltr" and ltr is None:
            raise ValueError("The learning to rank model is not available")
        if any(s not in self.pos for s in seeds):
            raise ValueError("Unknown seed paper")
        if not 0 <= diversity <= 1:
            raise ValueError("Diversity must be between zero and one")
        if not seeds:
            reason = "Cold start: one of the papers with the highest PageRank in the corpus."
            order = np.argsort(-self.pr, kind="stable")[:limit]
            return {"cold_start": True, "items": [dict(self.summary(i, float(self.pr[i])), reason=reason) for i in order]}

        eligible = np.ones(len(self.ids), dtype=bool)
        eligible[[self.pos[seed] for seed in seeds]] = False
        content = self.content_scores(seeds, eligible) if method != "coupling" else np.zeros(len(self.ids))
        walk = self.walk_scores(seeds) if method in {"walk", "ltr"} else np.zeros(len(self.ids))
        cociting = self.cociting_papers(seeds)
        ppr = self.ppr_scores(seeds, eligible) if method in PPR_METHODS else np.zeros(len(self.ids))
        hybrid = 0.7 * content + 0.3 * ppr
        if method == "cocitation":  # only papers cited together with a saved paper, in the order of their counts
            scores = np.zeros(len(self.ids))
            for pid, papers in cociting.items():
                scores[self.pos[pid]] = len(papers)
            order = self.mmr_select([self.pos[pid] for pid in co_citation_ranking(cociting)], scores, limit, diversity)
        elif method == "fusion":
            hybrid_rank = rank_positions(eligible_ranking(hybrid, eligible))
            cocitation_rank = rank_positions(self.pos[pid] for pid in co_citation_ranking(cociting))
            scores = reciprocal_rank_fusion([hybrid_rank, cocitation_rank], len(self.ids))
            order = self.mmr_select(eligible_ranking(scores, eligible), scores, limit, diversity)
        else:
            scores = {"popular": unit(self.pr), "content": content, "ppr": ppr, "hybrid": hybrid, "walk": walk,
                      "coupling": self.coupling_scores(seeds) if method == "coupling" else None,
                      "ltr": np.zeros(len(self.ids))}[method]
            signals = {}
            if method == "ltr":
                ids, score, rows = ltr.rank(self, seeds, (content, ppr, walk, cociting))
                for pid, value, row in zip(ids, score, rows):
                    scores[self.pos[pid]], signals[self.pos[pid]] = value, row
                eligible &= np.isin(np.arange(len(self.ids)), list(signals))
            if method == "walk":  # only papers the walk reaches
                eligible &= walk > 0
            if method == "coupling":
                eligible &= scores > 0
            order = self.mmr_select(eligible_ranking(scores, eligible), scores, limit, diversity)

        seed_terms = set(tokens(" ".join(self.texts[self.pos[s]] for s in seeds)))
        items = []
        for i in order:
            pid = self.ids[i]
            evidence = cociting.get(pid, [])
            shared = set(tokens(self.texts[i])) & seed_terms
            words = [x["term"] for x in self.keywords(pid, 20) if x["term"] in shared][:4]
            reason = {
                "popular": f"Global PageRank {self.pr[i]:.5f}.",
                "content": f"Content similarity {content[i]:.3f}.",
                "ppr": f"Personalized PageRank {ppr[i]:.3f}.",
                "hybrid": f"0.7 × content {content[i]:.3f} + 0.3 × personalized PageRank {ppr[i]:.3f}.",
                "cocitation": f"Cited together with a saved paper by {plural(len(evidence), 'paper')}.",
                "walk": f"Walk score {walk[i]:.4f}, through {plural(len(evidence), 'paper')} citing it together with "
                        "a saved paper.",
            }.get(method)
            if method == "fusion":
                cocited = f"cocitation rank {cocitation_rank[i]}" if i in cocitation_rank else "no cocitation"
                reason = f"Hybrid rank {hybrid_rank[i]} and {cocited}, merged by reciprocal rank fusion."
            if method == "ltr":
                reason = ltr_reason(scores[i], signals[i])
            coupling = self.coupling_evidence(pid, seeds) if method in {"ltr", "coupling"} else None
            if coupling:
                explanation = (f"Shares {plural(coupling['shared_count'], 'reference')} with "
                               f"\"{coupling['seed_title']}\" (bibliographic coupling {coupling['score']:.3f}).")
                reason = f"{reason} {explanation}" if reason else explanation
                if coupling["shared_community"] is not None:
                    reason += " Both papers are in the same citation-graph research community."
            if words and method in {"content", "hybrid", "fusion"}:
                reason += " Shared terms: " + ", ".join(words) + "."
            if diversity:
                reason += f" Reranked for diversity with weight {diversity:g}."
            item = dict(self.summary(i, float(scores[i])), reason=reason, shared_terms=words,
                        cociting_count=len(evidence), cociting=self.with_titles(evidence))
            if coupling:
                item["bibliographic_coupling"] = coupling
            items.append(item)
        return {"cold_start": False, "items": items}

    def subgraph(self, pid=None, limit=70, seeds=None):
        """The papers to draw in the citation graph: one paper and its neighbors, the saved papers and the papers
        they cite or that cite them, or else the papers with the highest PageRank. Neighbors with a higher PageRank
        come first."""
        if seeds is not None:
            seeds = [p for p in dict.fromkeys(seeds) if p in self.pos][:limit]
            neighborhood = {n for s in seeds for n in (*self.graph.predecessors(s), *self.graph.successors(s))}
            neighborhood -= set(seeds)
            ids = seeds + sorted(neighborhood, key=lambda p: (-self.pagerank[p], p))[:limit - len(seeds)]
        elif pid:
            if pid not in self.pos:
                raise KeyError(pid)
            neighborhood = set(self.graph.predecessors(pid)) | set(self.graph.successors(pid))
            ids = [pid] + sorted(neighborhood, key=lambda p: -self.pagerank[p])[:limit - 1]
        else:
            ids = sorted(self.ids, key=lambda p: -self.pagerank[p])[:limit]
        sub = self.graph.subgraph(ids)
        layout = nx.spring_layout(sub.to_undirected(), seed=42, iterations=100, k=0.75)
        nodes = [
            {
                "id": p,
                "title": self.by_id[p]["title"],
                "year": self.by_id[p].get("year"),
                "pagerank": self.pagerank[p],
                "community": self.communities[p],
                "x": float(layout[p][0]),
                "y": float(layout[p][1]),
            }
            for p in ids
        ]
        return {
            "nodes": nodes,
            "edges": [{"source": a, "target": b} for a, b in sub.edges],
            "direction": "citing → cited",
            "total_nodes": len(self.graph),
            "total_edges": self.graph.number_of_edges(),
        }

    def library_graph(self, seeds, suggestions):
        """How each suggestion connects to the saved papers: for every pair of a saved paper and a suggestion, the
        number of papers that cite both and the direct citation between them, if any. Pairs with neither are left out."""
        seeds = [p for p in dict.fromkeys(seeds) if p in self.pos]
        shown = [p for p in dict.fromkeys(suggestions) if p in self.pos and p not in seeds]
        citing = {p: set(self.graph.predecessors(p)) for p in seeds + shown}
        links = []
        for seed in seeds:
            for paper in shown:
                both = len(citing[seed] & citing[paper])
                direct = ("saved_cites" if self.graph.has_edge(seed, paper)
                          else "cites_saved" if self.graph.has_edge(paper, seed) else None)
                if both or direct:
                    links.append(dict(saved=seed, suggestion=paper, cociting=both, direct=direct))
        nodes = [dict(id=p, title=self.by_id[p]["title"], year=self.by_id[p].get("year"), role="saved", rank=None)
                 for p in seeds]
        nodes += [dict(id=p, title=self.by_id[p]["title"], year=self.by_id[p].get("year"), role="suggestion",
                       rank=i + 1) for i, p in enumerate(shown)]
        return {"nodes": nodes, "links": links}

    def stats(self):
        connected = list(nx.weakly_connected_components(self.graph))
        top = sorted(self.ids, key=lambda p: -self.pagerank[p])[:10]
        return {
            "papers": len(self.ids),
            "edges": self.graph.number_of_edges(),
            "communities": len(set(self.communities.values())),
            "isolates": len(list(nx.isolates(self.graph))),
            "largest_component": max(map(len, connected), default=0),
            "abstracts": sum(bool(p.get("abstract")) for p in self.papers),
            "sources": dict(Counter(p["source"] for p in self.papers)),
            "years": dict(sorted(Counter(p.get("year") for p in self.papers if p.get("year")).items())),
            "topics": dict(Counter(p["collection_topic"] for p in self.papers)),
            "top_papers": [self.summary(self.pos[p]) for p in top],
            "community_sizes": dict(Counter(self.communities.values())),
            "top_venues": Counter(p["venue"] for p in self.papers if p.get("venue") != "Unknown venue").most_common(8),
            "hubs": self.leaders(self.hubs),
            "authorities": self.leaders(self.authority),
            "community_summaries": self.community_summaries(),
        }

    def leaders(self, scores, n=5):
        """The n papers with the highest score, for the dashboard."""
        top = sorted(self.ids, key=lambda pid: (-scores[pid], pid))[:n]
        return [{"id": pid, "title": self.by_id[pid]["title"], "year": self.by_id[pid].get("year"),
                 "community": self.communities[pid], "score": float(scores[pid])} for pid in top]

    def community_summary(self, community, terms=4):
        """A Louvain community named by the top TF-IDF terms of its papers, with its size and its highest PageRank
        paper."""
        rows = [self.pos[pid] for pid, c in self.communities.items() if c == community]
        weights = np.asarray(self.tfidf[rows].mean(axis=0)).ravel()
        central = max(rows, key=lambda i: (self.pr[i], -i))
        return {"community": community, "size": len(rows),
                "terms": [str(self.features[j]) for j in np.argsort(-weights, kind="stable")[:terms]],
                "central": {"id": self.ids[central], "title": self.papers[central]["title"]}}

    def community_summaries(self, n=8, terms=4):
        """The n largest Louvain communities. Community ids are numbered from the largest."""
        return [self.community_summary(c, terms) for c in sorted(set(self.communities.values()))[:n]]
