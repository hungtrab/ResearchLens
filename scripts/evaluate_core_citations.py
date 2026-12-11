"""Core-citation masking and learning-to-rank evaluation with GLM 5.3 Flash.

Instead of hiding a uniform random third of each citing paper's references, asks z-ai/glm-5.3-flash to read the citing
paper (title + abstract) and its candidate in-cutoff references (title + year + short abstract) and select the exact
len(refs) // 3 most essential / core references.

Evaluates:
1. All eight recommenders (including the current random-masked LTR) plus core-masked LTR variants on Core-masked Test 1.
2. Side-by-side comparison of random-masked LTR vs core-masked LTR across Test 1 (core & random), Test 2 (author
   history), Test 3 (random split), and Papers of 2026.

Run: uv run python -m scripts.evaluate_core_citations
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from researchlens.evaluation import (
    BASELINES,
    bootstrap_mean,
    cut_engine,
    ranking_metrics,
    run_task,
    summarize_tasks,
    year,
)
from researchlens.ltr import LTRModel, SIGNALS, candidates, with_ranks
from scripts.train_ltr import TRAIN_CUTOFFS, VALIDATION_CUTOFF, WINDOW, author_tasks, weights

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "z-ai/glm-5.3-flash"
CACHE_PATH = ROOT / "artifacts/core_mask_cache.jsonl"
OUT_PATH = ROOT / "artifacts/core_citation_eval.json"
CORE_MODEL_PATH = ROOT / "artifacts/ltr_model_core.pkl"

SYSTEM_PROMPT = (
    "You are an expert bibliometrics annotator. Given a citing paper and its numbered list of references, "
    "select the exact number of CORE references that are most directly essential to the citing paper's main "
    "problem, methodology, or direct baseline comparison (excluding incidental background or generic tools). "
    "Keep any internal reasoning very brief (under 60 words). "
    'Respond with ONLY a valid JSON object: {"core_indices": [1-based integers]}.'
)


def load_api_key():
    if os.environ.get("NVIDIA_API_KEY"):
        return os.environ["NVIDIA_API_KEY"].strip()
    env_path = ROOT / "llm_api/.env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "NVIDIA_API_KEY":
                return v.strip().strip("'\"")
    raise RuntimeError("NVIDIA_API_KEY not found in environment or llm_api/.env")


def clean_text(text, limit):
    return " ".join((text or "").split())[:limit]


def task_key(paper_id, refs):
    digest = hashlib.sha256(",".join(refs).encode()).hexdigest()[:12]
    return f"{paper_id}:{digest}", digest


def build_prompt(citing, refs, by_id, k, extra_reminder=False):
    lines = []
    for i, ref_id in enumerate(refs, 1):
        rp = by_id[ref_id]
        snippet = clean_text(rp.get("abstract"), 200)
        lines.append(f"[{i}] {clean_text(rp.get('title'), 180)} ({rp.get('year')}) -- {snippet}")
    reminder = (
        f"IMPORTANT: Output EXACTLY {k} distinct integers between 1 and {len(refs)} in core_indices.\n"
        if extra_reminder else ""
    )
    return (
        f"Citing paper: {clean_text(citing.get('title'), 220)} ({citing.get('year')})\n"
        f"Abstract: {clean_text(citing.get('abstract'), 700)}\n\n"
        f"Select exactly {k} CORE references out of the {len(refs)} candidates below (indices 1..{len(refs)}).\n"
        f"{reminder}"
        + "\n".join(lines)
    )


def parse_indices(content, n_refs, k):
    if not content:
        return None
    text = content.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    obj = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                obj = None
    raw = None
    if isinstance(obj, dict):
        for key in ("core_indices", "indices", "core", "selected"):
            if isinstance(obj.get(key), list):
                raw = obj[key]
                break
    elif isinstance(obj, list):
        raw = obj
    if raw is None:
        # Fallback: try extracting bracketed list of integers
        m = re.search(r"\[([0-9,\s]+)\]", text)
        if m:
            raw = [int(x.strip()) for x in m.group(1).split(",") if x.strip().isdigit()]
    if not raw:
        return None
    seen, valid = set(), []
    for item in raw:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= n_refs and idx not in seen:
            seen.add(idx)
            valid.append(idx)
    if len(valid) >= k:
        return valid[:k]
    return None


def call_glm(api_key, prompt, low_effort=False, max_tokens=4096):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if low_effort:
        payload["reasoning_effort"] = "low"
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode())


def select_core_for_item(api_key, citing, refs, by_id):
    k = len(refs) // 3
    key, digest = task_key(citing["id"], refs)
    attempts = [
        (False, 4096, False),
        (True, 1024, False),
        (True, 1024, True),
    ]
    last_usage = {}
    used_low_effort = False
    for attempt_idx, (low_effort, max_tokens, reminder) in enumerate(attempts):
        prompt = build_prompt(citing, refs, by_id, k, extra_reminder=reminder)
        data = None
        for net_try in range(4):
            try:
                data = call_glm(api_key, prompt, low_effort=low_effort, max_tokens=max_tokens)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(2.0 * (2 ** net_try))
        if not data:
            continue
        last_usage = data.get("usage") or {}
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content")
        chosen = parse_indices(content, len(refs), k)
        if chosen is not None:
            used_low_effort = low_effort
            hidden = sorted(refs[i - 1] for i in chosen)
            return {
                "key": key,
                "paper_id": citing["id"],
                "refs_sha256": digest,
                "n_refs": len(refs),
                "k": k,
                "hidden": hidden,
                "chosen_indices": chosen,
                "model": MODEL,
                "low_effort_retry": used_low_effort,
                "attempt": attempt_idx + 1,
                "fallback": False,
                "prompt_tokens": last_usage.get("prompt_tokens", 0),
                "completion_tokens": last_usage.get("completion_tokens", 0),
                "reasoning_tokens": (last_usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
            }
    # Deterministic fallback if all LLM attempts failed
    hidden = sorted(refs[:k])
    return {
        "key": key,
        "paper_id": citing["id"],
        "refs_sha256": digest,
        "n_refs": len(refs),
        "k": k,
        "hidden": hidden,
        "chosen_indices": list(range(1, k + 1)),
        "model": MODEL,
        "low_effort_retry": True,
        "attempt": len(attempts),
        "fallback": True,
        "prompt_tokens": last_usage.get("prompt_tokens", 0),
        "completion_tokens": last_usage.get("completion_tokens", 0),
        "reasoning_tokens": (last_usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
    }


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cache[row["key"]] = row
    return cache


def collect_required_items(papers, without_test3):
    items = {}
    # Train cutoffs 2010..2018 (without Test 3 links, exact match to train_ltr.py)
    for cutoff in TRAIN_CUTOFFS:
        engine = cut_engine(without_test3, cutoff)
        last = min(cutoff + WINDOW, 2020)
        ids = set(engine.ids)
        for p in without_test3:
            if not cutoff < year(p) <= last:
                continue
            refs = sorted(ids & set(p.get("references", [])))
            if len(refs) >= 6:
                key, _ = task_key(p["id"], refs)
                items.setdefault(key, (p, refs))
    # Test 1 cutoff 2020 (full papers, exact match to evaluate_temporal.py)
    eng2020 = cut_engine(papers, 2020)
    ids2020 = set(eng2020.ids)
    for p in sorted(papers, key=lambda x: x["id"]):
        if year(p) <= 2020:
            continue
        refs = sorted(ids2020 & set(p.get("references", [])))
        if len(refs) >= 6:
            key, _ = task_key(p["id"], refs)
            items.setdefault(key, (p, refs))
    return items


def populate_cache(items, by_id, workers=6):
    cache = load_cache(CACHE_PATH)
    missing = [(k, v) for k, v in items.items() if k not in cache]
    print(f"Core mask cache: {len(cache)} cached, {len(missing)} to query via {MODEL}", flush=True)
    if not missing:
        return cache
    api_key = load_api_key()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done = 0
    fallbacks = 0
    t0 = time.time()
    with CACHE_PATH.open("a") as sink, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(select_core_for_item, api_key, p, refs, by_id): k for k, (p, refs) in missing}
        for fut in as_completed(futures):
            row = fut.result()
            with lock:
                cache[row["key"]] = row
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                done += 1
                if row["fallback"]:
                    fallbacks += 1
                if done % 25 == 0 or done == len(missing):
                    rate = done / max(time.time() - t0, 1e-6)
                    eta = (len(missing) - done) / max(rate, 1e-6)
                    print(
                        f"  [{done}/{len(missing)}] {rate:.2f} req/s, ETA {eta:.0f}s, fallbacks={fallbacks}",
                        flush=True,
                    )
    return cache


def fit_logistic(tasks, sample_weight=None):
    x = np.vstack([with_ranks(feat) for _, feat, _ in tasks])
    y = np.concatenate([[pid in targets for pid in ids] for ids, _, targets in tasks])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if sample_weight is not None:
        w = np.concatenate([np.full(len(ids), wt, dtype=float) for (ids, _, _), wt in zip(tasks, sample_weight)])
        model.fit(x, y, logisticregression__sample_weight=w)
    else:
        model.fit(x, y)
    return model


def top_ten(ids, score, source=None):
    return [ids[i] for i in np.argsort(-score, kind="stable") if ids[i] != source][:10]


def score_ltr_on_tasks(model, task_rows):
    ndcgs, hits, precs, recs, maps = [], [], [], [], []
    for ids, feat, targets, source in task_rows:
        probs = model.predict_proba(with_ranks(feat))[:, 1]
        order = top_ten(ids, probs, source)
        m = ranking_metrics(order, targets)
        ndcgs.append(m["ndcg_at_10"])
        precs.append(m["precision_at_10"])
        recs.append(m["recall_at_10"])
        maps.append(m["map"])
        hits.append(float(bool(set(order) & targets)))
    return {
        "tasks": len(ndcgs),
        "ndcg": float(np.mean(ndcgs)),
        "precision": float(np.mean(precs)),
        "map": float(np.mean(maps)),
        "recall": float(np.mean(recs)),
        "hit": float(np.mean(hits)),
        "per_task_ndcg": ndcgs,
    }


def paired(a, b):
    delta = [x - y for x, y in zip(a, b)]
    return {"mean": float(np.mean(delta)), "ci95": bootstrap_mean(delta)}


def mask_diagnostics(papers, cache):
    """Compare GLM-selected core citations vs kept references on Test 1 (post-2020, cutoff=2020)."""
    eng2020 = cut_engine(papers, 2020)
    full_eng = cut_engine(papers, 2026)
    ids2020 = set(eng2020.ids)
    in_deg = {pid: eng2020.graph.in_degree(pid) for pid in eng2020.ids}
    years = {p["id"]: year(p) for p in papers}
    orig_test1 = {
        t["source"]: set(t["targets"])
        for t in json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    }

    overlaps = []
    core_cites, kept_cites = [], []
    core_sim, kept_sim = [], []
    core_year, kept_year = [], []

    for p in sorted(papers, key=lambda x: x["id"]):
        if year(p) <= 2020:
            continue
        refs = sorted(ids2020 & set(p.get("references", [])))
        if len(refs) < 6:
            continue
        key, _ = task_key(p["id"], refs)
        hidden = set(cache[key]["hidden"])
        kept = set(refs) - hidden
        rand_hidden = orig_test1[p["id"]]
        overlaps.append(len(hidden & rand_hidden) / len(hidden))

        p_vec = full_eng.tfidf[full_eng.pos[p["id"]]]
        for r in hidden:
            core_cites.append(in_deg[r])
            core_year.append(years[r])
            core_sim.append(float((p_vec @ full_eng.tfidf[full_eng.pos[r]].T).toarray()[0, 0]))
        for r in kept:
            kept_cites.append(in_deg[r])
            kept_year.append(years[r])
            kept_sim.append(float((p_vec @ full_eng.tfidf[full_eng.pos[r]].T).toarray()[0, 0]))

    return {
        "test1_tasks": len(overlaps),
        "mean_overlap_with_random_mask": float(np.mean(overlaps)),
        "core_mean_tfidf_sim_to_citing": float(np.mean(core_sim)),
        "kept_mean_tfidf_sim_to_citing": float(np.mean(kept_sim)),
        "core_mean_in_degree_at_2020": float(np.mean(core_cites)),
        "kept_mean_in_degree_at_2020": float(np.mean(kept_cites)),
        "core_mean_pub_year": float(np.mean(core_year)),
        "kept_mean_pub_year": float(np.mean(kept_year)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    t0 = time.time()

    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    by_id = {p["id"]: p for p in papers}
    split = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden_test3 = {(t["paper_id"], r) for t in split for r in t["relevant"]}
    without_test3 = [
        dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden_test3])
        for p in papers
    ]

    # 1. Run / load GLM 5.3 Flash core-citation masks for Train (2010-2018) and Test 1 (2020)
    items = collect_required_items(papers, without_test3)
    cache = populate_cache(items, by_id, workers=args.workers)
    clean_count = sum(1 for k in items if not cache[k]["fallback"])
    low_retry_count = sum(1 for k in items if cache[k].get("low_effort_retry"))
    print(f"GLM masks ready: {clean_count}/{len(items)} clean (low_effort_retries={low_retry_count})", flush=True)

    # 2. Build core-masked training tables (2010..2018)
    tables_core = {}
    weights_core_3x = {}
    masked_counts, author_counts = {}, {}
    for cutoff in TRAIN_CUTOFFS:
        engine = cut_engine(without_test3, cutoff)
        last = min(cutoff + WINDOW, 2020)
        ids = set(engine.ids)
        m_tasks = []
        for p in without_test3:
            if not cutoff < year(p) <= last:
                continue
            refs = sorted(ids & set(p.get("references", [])))
            if len(refs) >= 6:
                key, _ = task_key(p["id"], refs)
                hidden = set(cache[key]["hidden"])
                seeds = sorted(set(refs) - hidden)
                m_tasks.append((p["id"], seeds, hidden))
        a_tasks = list(author_tasks(without_test3, engine, cutoff, last))
        masked_counts[cutoff] = len(m_tasks)
        author_counts[cutoff] = len(a_tasks)
        combined = m_tasks + a_tasks
        tables_core[cutoff] = [(*candidates(engine, seeds), set(targets)) for _, seeds, targets in combined]
        weights_core_3x[cutoff] = [3.0] * len(m_tasks) + [1.0] * len(a_tasks)
        print(f"  train cut {cutoff}: {len(m_tasks)} core-masked + {len(a_tasks)} author tasks", flush=True)

    early = [c for c in TRAIN_CUTOFFS if c + WINDOW <= VALIDATION_CUTOFF]
    early_tasks = [t for c in early for t in tables_core[c]]
    early_w3 = [w for c in early for w in weights_core_3x[c]]
    all_tasks = [t for c in TRAIN_CUTOFFS for t in tables_core[c]]
    all_w3 = [w for c in TRAIN_CUTOFFS for w in weights_core_3x[c]]
    val_tasks = [(ids, feat, targets, None) for ids, feat, targets in tables_core[VALIDATION_CUTOFF]]

    # Fit core-masked LTR models (1x and 3x masked-task weight)
    early_core = fit_logistic(early_tasks)
    early_core_3x = fit_logistic(early_tasks, sample_weight=early_w3)
    model_core = fit_logistic(all_tasks)
    model_core_3x = fit_logistic(all_tasks, sample_weight=all_w3)
    ltr_random = LTRModel.load(ROOT / "artifacts/ltr_model.pkl")
    ltr_core = LTRModel(model_core)
    ltr_core_3x = LTRModel(model_core_3x)

    val_core = score_ltr_on_tasks(early_core, val_tasks)
    val_core_3x = score_ltr_on_tasks(early_core_3x, val_tasks)
    print(f"Core validation (cut 2018): ltr_core={val_core['ndcg']:.4f}, ltr_core_3x={val_core_3x['ndcg']:.4f}", flush=True)

    # Save ltr_core model separately (do not overwrite artifacts/ltr_model.pkl)
    with CORE_MODEL_PATH.open("wb") as handle:
        pickle.dump({"model": model_core, "signals": SIGNALS, "model_3x": model_core_3x}, handle)

    # 3. Evaluate ALL 8 methods + ltr_core + ltr_core_3x on Core-masked Test 1 (cutoff=2020)
    eng2020 = cut_engine(papers, 2020)
    ids2020 = set(eng2020.ids)
    core_test1_obs = []
    for p in sorted(papers, key=lambda x: x["id"]):
        if year(p) <= 2020:
            continue
        refs = sorted(ids2020 & set(p.get("references", [])))
        if len(refs) < 6:
            continue
        key, _ = task_key(p["id"], refs)
        hidden = set(cache[key]["hidden"])
        seeds = sorted(set(refs) - hidden)
        methods = run_task(eng2020, seeds, hidden, ltr_random)
        for name, ranker in (("ltr_core", ltr_core), ("ltr_core_3x", ltr_core_3x)):
            items_rec = eng2020.recommend(seeds, 11, "ltr", 0, ranker)["items"]
            top10 = [it["id"] for it in items_rec][:10]
            m = ranking_metrics(top10, hidden)
            methods[name] = {
                "top10": top10,
                "ndcg": m["ndcg_at_10"],
                "precision": m["precision_at_10"],
                "map": m["map"],
                "recall": m["recall_at_10"],
                "hit": float(bool(set(top10) & hidden)),
            }
        core_test1_obs.append({
            "source": p["id"],
            "year": p["year"],
            "seeds": seeds,
            "targets": sorted(hidden),
            "methods": methods,
        })

    core_summary, core_paired = summarize_tasks(core_test1_obs)
    # Add paired comparisons involving ltr_core and ltr_core_3x on Core-masked Test 1
    for a, b in (
        ("ltr_core", "ltr"),
        ("ltr_core_3x", "ltr"),
        ("ltr_core", "walk"),
        ("ltr_core", "fusion"),
        ("ltr_core_3x", "walk"),
        ("ltr_core_3x", "fusion"),
    ):
        delta = [o["methods"][a]["ndcg"] - o["methods"][b]["ndcg"] for o in core_test1_obs]
        core_paired[f"{a}_minus_{b}"] = {"mean": float(np.mean(delta)), "ci95": bootstrap_mean(delta)}

    # 4. Cross-suite comparison of ltr (random-masked) vs ltr_core vs ltr_core_3x across ALL 5 benchmarks
    test1_rand = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    test2_auth = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    test3_obs = {t["source"]: t for t in json.loads((ROOT / "artifacts/random_split.json").read_text())["observations"]}
    fresh_2026 = json.loads((ROOT / "artifacts/temporal_recovery_fresh_2026.json").read_text())["observations"]

    eng_full = cut_engine(without_test3, 2026)
    eng_2025 = cut_engine(papers, 2025)

    suites = {
        "test1_core": (eng2020, [(o["seeds"], set(o["targets"]), None) for o in core_test1_obs]),
        "test1_random": (eng2020, [(o["seeds"], set(o["targets"]), None) for o in test1_rand]),
        "test2_author": (eng2020, [(o["seeds"], set(o["targets"]), None) for o in test2_auth]),
        "test3_random_split": (
            eng_full,
            [(t["seeds"], set(t["relevant"]), t["paper_id"]) for t in split],
        ),
        "fresh_2026": (eng_2025, [(o["seeds"], set(o["targets"]), None) for o in fresh_2026]),
    }

    suite_comparison = {}
    for sname, (eng, raw_tasks) in suites.items():
        feat_tasks = [(*candidates(eng, seeds), targets, src) for seeds, targets, src in raw_tasks]
        s_rand = score_ltr_on_tasks(ltr_random.model, feat_tasks)
        s_core = score_ltr_on_tasks(model_core, feat_tasks)
        s_core3 = score_ltr_on_tasks(model_core_3x, feat_tasks)
        # Also include walk & fusion baselines for context
        if sname == "test1_core":
            walk_ndcg = core_summary["walk"]["ndcg"]
            fusion_ndcg = core_summary["fusion"]["ndcg"]
        elif sname == "test1_random":
            s = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["summary"]
            walk_ndcg, fusion_ndcg = s["walk"]["ndcg"], s["fusion"]["ndcg"]
        elif sname == "test2_author":
            s = json.loads((ROOT / "artifacts/author_next.json").read_text())["summary"]
            walk_ndcg, fusion_ndcg = s["walk"]["ndcg"], s["fusion"]["ndcg"]
        elif sname == "test3_random_split":
            s = json.loads((ROOT / "artifacts/random_split.json").read_text())["summary"]
            walk_ndcg, fusion_ndcg = s["walk"]["ndcg"], s["fusion"]["ndcg"]
        else:
            s = json.loads((ROOT / "artifacts/temporal_recovery_fresh_2026.json").read_text())["summary"]
            walk_ndcg, fusion_ndcg = s["walk"]["ndcg"], s["fusion"]["ndcg"]

        suite_comparison[sname] = {
            "tasks": len(raw_tasks),
            "walk_ndcg": walk_ndcg,
            "fusion_ndcg": fusion_ndcg,
            "ltr_random": {k: v for k, v in s_rand.items() if k != "per_task_ndcg"},
            "ltr_core": {k: v for k, v in s_core.items() if k != "per_task_ndcg"},
            "ltr_core_3x": {k: v for k, v in s_core3.items() if k != "per_task_ndcg"},
            "ltr_core_minus_ltr_random": paired(s_core["per_task_ndcg"], s_rand["per_task_ndcg"]),
            "ltr_core_3x_minus_ltr_random": paired(s_core3["per_task_ndcg"], s_rand["per_task_ndcg"]),
        }

    # Check Test 3 observation key consistency
    assert len(test3_obs) == len(split)

    result = {
        "model": MODEL,
        "unique_pairs": len(items),
        "clean_llm_selections": clean_count,
        "low_effort_retries": low_retry_count,
        "fallbacks": len(items) - clean_count,
        "train_masked_tasks_per_cutoff": masked_counts,
        "train_author_tasks_per_cutoff": author_counts,
        "diagnostics_test1": mask_diagnostics(papers, cache),
        "weights": {
            "ltr_random": weights(ltr_random.model),
            "ltr_core": weights(model_core),
            "ltr_core_3x": weights(model_core_3x),
        },
        "validation_core_2018": {
            "ltr_core": {k: v for k, v in val_core.items() if k != "per_task_ndcg"},
            "ltr_core_3x": {k: v for k, v in val_core_3x.items() if k != "per_task_ndcg"},
        },
        "test1_core": {
            "cutoff_year": 2020,
            "tasks": len(core_test1_obs),
            "hidden_edges": sum(len(o["targets"]) for o in core_test1_obs),
            "summary": core_summary,
            "paired": core_paired,
        },
        "suite_comparison": suite_comparison,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"\nSaved {OUT_PATH} in {result['elapsed_seconds']}s")
    print("\n=== Test 1 Core-masked (214 tasks) ===")
    for m in (*BASELINES, "ltr", "ltr_core", "ltr_core_3x"):
        row = core_summary[m]
        print(f"  {m:12s} nDCG={row['ndcg']:.4f}  Hit@10={row['hit']:.4f}  Recall={row['recall']:.4f}  MAP={row['map']:.4f}")
    print("\n=== Cross-suite LTR comparison (nDCG@10) ===")
    for sname, s in suite_comparison.items():
        d1 = s["ltr_core_minus_ltr_random"]
        d3 = s["ltr_core_3x_minus_ltr_random"]
        print(
            f"  {sname:20s} walk={s['walk_ndcg']:.4f} fusion={s['fusion_ndcg']:.4f} "
            f"ltr_rand={s['ltr_random']['ndcg']:.4f} "
            f"ltr_core={s['ltr_core']['ndcg']:.4f} ({d1['mean']:+.4f} [{d1['ci95'][0]:+.4f},{d1['ci95'][1]:+.4f}]) "
            f"ltr_core3x={s['ltr_core_3x']['ndcg']:.4f} ({d3['mean']:+.4f} [{d3['ci95'][0]:+.4f},{d3['ci95'][1]:+.4f}])"
        )


if __name__ == "__main__":
    main()
