"""Structure of the citation graph that the report quotes beyond results.json: dangling papers, the papers outside the
largest component, the communities that are not single isolated papers, and how many communities the top K papers of
PageRank, HITS authority and HITS hub span.

    uv run python scripts/graph_structure.py
"""
import json
from collections import Counter
from pathlib import Path

import networkx as nx

from researchlens.embedding import document_vectors
from researchlens.mining import MiningEngine
from scripts.evaluate import read_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    papers = read_rows(ROOT / "data/papers.jsonl")
    engine = MiningEngine(papers, document_vectors(papers, ROOT / "artifacts/bge.npz")[0])
    graph, community = engine.graph, engine.communities
    isolates = set(nx.isolates(graph))
    sizes = Counter(community.values())
    connected = Counter(community[p] for p in graph if p not in isolates)
    largest = max(nx.weakly_connected_components(graph), key=len)
    top = {name: sorted(scores, key=lambda p: -scores[p])
           for name, scores in (("pagerank", engine.pagerank), ("authority", engine.authority), ("hub", engine.hubs))}
    result = {
        "dangling": sum(graph.out_degree(p) == 0 for p in graph),
        "isolates": len(isolates),
        "largest_component": len(largest),
        "outside_largest_not_isolated": len(graph) - len(largest) - len(isolates),
        "reciprocal_pairs": sum(graph.has_edge(v, u) for u, v in graph.edges()) // 2,
        "undirected_edges": graph.to_undirected().number_of_edges(),
        "communities": len(sizes),
        "communities_not_isolated": len(connected),
        "papers_not_isolated": sum(connected.values()),
        "papers_in_eight_largest": sum(n for _, n in sizes.most_common(8)),
        "communities_in_top": {str(k): {name: len({community[p] for p in ids[:k]}) for name, ids in top.items()}
                               for k in (10, 20, 50)},
    }
    (ROOT / "artifacts/graph_structure.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
