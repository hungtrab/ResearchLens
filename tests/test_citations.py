from researchlens.citations import readable


def test_only_whole_sentences_are_readable():
    """Sentences cut off at either end, lists of references and rows of tables are not."""
    cut = ["…of graph convolutional networks (GCN), a class of GNNs. Intuitively, GCNs learn node representations by",
           ", 2018) both capture the long-range dependency with IGNN offering a better performance for longer chains.",
           "Following existing studies (Kipf and Welling, 2016), we use the standard data splits from (Yang et al.",
           "Graph pooling layers include DiffPool and MinCut pooling, as in the graph pooling of Ying et al.",
           "SGC (Wu et al., 2019a) GCN (Kipf and Welling, 2016) struct2vec (Dai et al., 2016) SSE (Dai et al., 2018) IGNN "
           "To further manifest the scalability of IGNN towards larger graphs, we conduct experiments on a large…"]
    lists = ["BM25 [3], DPR [4], ColBERT [5] and SPLADE [6].",
             "Social DifNet [198] SIGIR 2019 GraphRec [43] WWW 2019 DiffNet++ [199] TKDE 2020.",
             "SR-GNN [203] directed graph gated GNN GC-SAN [215] directed graph gated GNN."]
    whole = ["BM25 [3] remains a strong baseline here.",
             "The recent QuatE model (Zhang et al., 2019) learns KG embeddings using quaternions.",
             "[27] introduced a simple but powerful architecture for semi-supervised classification.",
             "(Kipf and Welling, 2016) introduced a simple but powerful architecture for graphs."]
    assert [readable(text) for text in cut + lists] == [False] * len(cut + lists)
    assert [readable(text) for text in whole] == [True] * len(whole)


def test_a_long_table_is_not_readable():
    table = ("Graph Construction Network Design Design for Collaborative Filtering GCMC [8] user-item GCN weight sharing "
             "among relations NGCF [181] user-item GCN enhance propagated information DGCF [183] user-item GAT "
             "disentangled representations LightGCN [65] user-item LightGCN remove transformation and nonlinearity.")
    assert not readable(table)
