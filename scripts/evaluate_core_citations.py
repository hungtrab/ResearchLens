"""Core-citation masking and learning-to-rank evaluation with GLM 5.3 Flash.

Instead of hiding a uniform random third of each citing paper's references, asks z-ai/glm-5.3-flash to read each citing
paper (title + abstract) and its candidate in-cutoff references (title + year + short abstract) and select the exact
len(refs) // 3 most essential / core references.

Rate-limit engineering (calibrated to NVIDIA NIM free-tier constraints):
- Packs up to 5 papers per request (capped at ~3,800 estimated prompt tokens) so 360 papers take ~75 HTTP requests
  instead of 360 (well below the ~300 req/window upstream cap).
- Uses reasoning_effort="low" so completion stays ~15-25 tokens/paper instead of ~320 reasoning tokens/paper.
- Runs sequentially (workers=1) with a strict token-bucket pacer (default min_interval=4.0s -> <=15 RPM, well under
  NVIDIA's 40 RPM limit) and zero concurrent bursts.
- Never writes fallback entries on HTTP 429 / network errors; supports --wait-for-reset to probe gently every 5 minutes
  until the upstream quota window reopens.

Run:
    uv run python -m scripts.evaluate_core_citations --check-rate-limit
    uv run python -m scripts.evaluate_core_citations --wait-for-reset
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import time
import urllib.error
import urllib.request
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
from scripts.train_ltr import MASKS, TRAIN_CUTOFFS, VALIDATION_CUTOFF, WINDOW, author_tasks, masked_tasks, weights

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "z-ai/glm-5.3-flash"
CACHE_PATH = ROOT / "artifacts/core_mask_cache.jsonl"
OUT_PATH = ROOT / "artifacts/core_citation_eval.json"
CORE_MODEL_PATH = ROOT / "artifacts/ltr_model_core.pkl"

SYSTEM_PROMPT_BATCH = (
    "You are an expert bibliometrics annotator. You will receive one or more numbered tasks (T1, T2, ...). "
    "For each task, read the citing paper and its numbered references, and select the exact requested number of CORE "
    "references that are most directly essential to the citing paper's main problem, methodology, or direct baseline "
    "comparison (excluding incidental background or generic tools). "
    'Respond with ONLY a valid JSON object mapping each task label to a list of 1-based integers, e.g. '
    '{"T1": [2, 5], "T2": [1, 4, 7]}. No prose or markdown.'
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


def format_task_block(label, citing, refs, by_id):
    k = len(refs) // 3
    lines = []
    for i, ref_id in enumerate(refs, 1):
        rp = by_id[ref_id]
        snippet = clean_text(rp.get("abstract"), 180)
        lines.append(f"  [{i}] {clean_text(rp.get('title'), 160)} ({rp.get('year')}) -- {snippet}")
    return (
        f"=== {label}: select EXACTLY {k} core indices from 1..{len(refs)} ===\n"
        f"Citing paper: {clean_text(citing.get('title'), 200)} ({citing.get('year')})\n"
        f"Abstract: {clean_text(citing.get('abstract'), 600)}\n"
        "References:\n" + "\n".join(lines)
    )


def estimate_tokens(text):
    return max(1, len(text) // 4)


def pack_batches(missing_items, by_id, max_batch_size=5, max_prompt_tokens=3800):
    """Group (key, (citing, refs)) items into token-bounded batches to cut HTTP requests ~5x."""
    batches = []
    current = []
    current_tokens = 140  # system prompt overhead
    for key, (citing, refs) in missing_items:
        block_toks = estimate_tokens(format_task_block("T1", citing, refs, by_id))
        if current and (len(current) >= max_batch_size or current_tokens + block_toks > max_prompt_tokens):
            batches.append(current)
            current = []
            current_tokens = 140
        current.append((key, citing, refs))
        current_tokens += block_toks
    if current:
        batches.append(current)
    return batches


def build_batch_prompt(batch, by_id, extra_reminder=False):
    blocks = []
    schema_hint = {}
    for idx, (_, citing, refs) in enumerate(batch, 1):
        label = f"T{idx}"
        blocks.append(format_task_block(label, citing, refs, by_id))
        schema_hint[label] = f"<{len(refs) // 3} distinct ints in 1..{len(refs)}>"
    reminder = (
        "IMPORTANT: Every task key MUST contain the exact requested count of distinct valid integers.\n"
        if extra_reminder
        else ""
    )
    return (
        f"Return ONLY JSON with keys {list(schema_hint.keys())}: {json.dumps(schema_hint)}\n"
        f"{reminder}\n" + "\n\n".join(blocks)
    )


def _extract_valid_list(raw, n_refs, k):
    if not isinstance(raw, list):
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
    return valid[:k] if len(valid) >= k else None


def parse_batch_response(content, batch):
    """Parse JSON response mapping T1..Tm -> valid core index lists. Returns dict[key -> chosen_indices]."""
    if not content:
        return {}
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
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
    if not isinstance(obj, dict):
        return {}

    parsed = {}
    for idx, (key, _, refs) in enumerate(batch, 1):
        label = f"T{idx}"
        k = len(refs) // 3
        raw = obj.get(label)
        if raw is None and len(batch) == 1:
            for alt in ("core_indices", "indices", "core", "selected"):
                if isinstance(obj.get(alt), list):
                    raw = obj[alt]
                    break
        valid = _extract_valid_list(raw, len(refs), k)
        if valid is not None:
            parsed[key] = valid
    return parsed


def call_glm(api_key, messages, low_effort=True, max_tokens=1024):
    payload = {
        "model": MODEL,
        "messages": messages,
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


def probe_api(api_key):
    """Send 1 minimal request to check whether NVIDIA NIM is currently accepting calls."""
    try:
        call_glm(
            api_key,
            [{"role": "user", "content": "Reply OK"}],
            low_effort=True,
            max_tokens=8,
        )
        return True, "HTTP 200 OK"
    except urllib.error.HTTPError as err:
        body = err.read().decode(errors="replace")[:200]
        return False, f"HTTP {err.code}: {body}"
    except Exception as err:
        return False, f"{type(err).__name__}: {err}"


class Pacer:
    """Strict single-stream request pacer (never exceeds 60/min_interval RPM)."""

    def __init__(self, min_interval=4.0):
        self.min_interval = min_interval
        self._next_at = 0.0

    def wait(self):
        now = time.time()
        if now < self._next_at:
            time.sleep(self._next_at - now)
        self._next_at = time.time() + self.min_interval


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("fallback"):
                cache[row["key"]] = row
    return cache


def collect_required_items(papers, without_test3):
    items = {}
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


def populate_cache(items, by_id, min_interval=4.0, max_batch_size=5, max_prompt_tokens=3800,
                   wait_for_reset=False, probe_interval=300):
    cache = load_cache(CACHE_PATH)
    missing = [(k, v) for k, v in items.items() if k not in cache]
    batches = pack_batches(missing, by_id, max_batch_size=max_batch_size, max_prompt_tokens=max_prompt_tokens)
    print(
        f"Core mask cache: {len(cache)} cached, {len(missing)} remaining "
        f"({len(batches)} batched requests @ <= {60.0 / min_interval:.1f} RPM)",
        flush=True,
    )
    if not missing:
        return cache

    api_key = load_api_key()
    # Gentle pre-flight probe so we never hammer an active 429 window
    while True:
        ok, msg = probe_api(api_key)
        if ok:
            print(f"API probe succeeded ({msg}); starting batched run...", flush=True)
            break
        if not wait_for_reset:
            raise RuntimeError(
                f"NVIDIA API currently unavailable ({msg}). Re-run later or pass --wait-for-reset to auto-resume."
            )
        print(f"  [waiting for quota reset] {msg} -- re-probing in {probe_interval}s...", flush=True)
        time.sleep(probe_interval)

    pacer = Pacer(min_interval=min_interval)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total_target = len(missing)
    saved_this_run = 0
    http_calls = 0

    def run_batches(batch_list, low_effort=True, extra_reminder=False, attempt_num=1):
        nonlocal saved_this_run, http_calls
        still_missing = []
        with CACHE_PATH.open("a") as sink:
            for b_idx, batch in enumerate(batch_list, 1):
                prompt = build_batch_prompt(batch, by_id, extra_reminder=extra_reminder)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_BATCH},
                    {"role": "user", "content": prompt},
                ]
                max_toks = max(512, 160 * len(batch)) if low_effort else 4096
                data = None
                for net_try in range(8):
                    pacer.wait()
                    http_calls += 1
                    try:
                        data = call_glm(api_key, messages, low_effort=low_effort, max_tokens=max_toks)
                        break
                    except urllib.error.HTTPError as err:
                        if err.code == 429:
                            if not wait_for_reset:
                                raise RuntimeError(
                                    f"Hit HTTP 429 after {http_calls} calls ({saved_this_run} newly cached). "
                                    "Progress saved; re-run later or use --wait-for-reset."
                                ) from err
                            wait_s = min(probe_interval, 60 * (2 ** min(net_try, 3)))
                            print(f"  [rate-limit 429] sleeping {wait_s}s before retrying batch {b_idx}...", flush=True)
                            time.sleep(wait_s)
                            continue
                        if err.code >= 500:
                            time.sleep(min(5 * (2 ** net_try), 60))
                            continue
                        raise
                    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                        time.sleep(min(4 * (2 ** net_try), 30))
                if not data:
                    raise RuntimeError("Exhausted network/429 retries; progress safely cached.")

                usage = data.get("usage") or {}
                content = (data.get("choices") or [{}])[0].get("message", {}).get("content")
                parsed = parse_batch_response(content, batch)
                share = max(len(batch), 1)
                for key, citing, refs in batch:
                    if key in parsed:
                        chosen = parsed[key]
                        _, digest = task_key(citing["id"], refs)
                        row = {
                            "key": key,
                            "paper_id": citing["id"],
                            "refs_sha256": digest,
                            "n_refs": len(refs),
                            "k": len(refs) // 3,
                            "hidden": sorted(refs[i - 1] for i in chosen),
                            "chosen_indices": chosen,
                            "model": MODEL,
                            "batch_size": len(batch),
                            "low_effort_retry": low_effort,
                            "attempt": attempt_num,
                            "fallback": False,
                            "prompt_tokens": usage.get("prompt_tokens", 0) // share,
                            "completion_tokens": usage.get("completion_tokens", 0) // share,
                            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                                "reasoning_tokens", 0
                            )
                            // share,
                        }
                        cache[key] = row
                        sink.write(json.dumps(row) + "\n")
                        saved_this_run += 1
                    else:
                        still_missing.append((key, (citing, refs)))
                sink.flush()
                if b_idx % 5 == 0 or b_idx == len(batch_list):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = saved_this_run / elapsed
                    eta = (total_target - saved_this_run) / max(rate, 1e-6)
                    print(
                        f"  batch [{b_idx}/{len(batch_list)}] saved={saved_this_run}/{total_target} "
                        f"http_calls={http_calls} rate={rate:.2f} papers/s ETA={eta:.0f}s",
                        flush=True,
                    )
        return still_missing

    # Pass 1: batched low-effort (fast, minimal tokens)
    rem = run_batches(batches, low_effort=True, extra_reminder=False, attempt_num=1)
    # Pass 2: retry any unparsed items individually with explicit reminder
    if rem:
        print(f"Retrying {len(rem)} items individually (pass 2)...", flush=True)
        rem = run_batches([[(k, p, r)] for k, (p, r) in rem], low_effort=True, extra_reminder=True, attempt_num=2)
    # Pass 3: retry any remaining with full reasoning
    if rem:
        print(f"Retrying {len(rem)} items with reasoning (pass 3)...", flush=True)
        rem = run_batches([[(k, p, r)] for k, (p, r) in rem], low_effort=False, extra_reminder=True, attempt_num=3)
    if rem:
        # Deterministic fallback ONLY for genuinely unparseable formatting after 3 successful HTTP passes
        with CACHE_PATH.open("a") as sink:
            for key, (citing, refs) in rem:
                k = len(refs) // 3
                _, digest = task_key(citing["id"], refs)
                row = {
                    "key": key,
                    "paper_id": citing["id"],
                    "refs_sha256": digest,
                    "n_refs": len(refs),
                    "k": k,
                    "hidden": sorted(refs[:k]),
                    "chosen_indices": list(range(1, k + 1)),
                    "model": MODEL,
                    "batch_size": 1,
                    "low_effort_retry": True,
                    "attempt": 3,
                    "fallback": True,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                }
                cache[key] = row
                sink.write(json.dumps(row) + "\n")
            sink.flush()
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
    parser.add_argument("--min-interval", type=float, default=4.0, help="seconds between HTTP requests (4.0s = 15 RPM)")
    parser.add_argument("--batch-size", type=int, default=5, help="max papers packed into one LLM call")
    parser.add_argument("--max-prompt-tokens", type=int, default=3800, help="estimated prompt token cap per batch")
    parser.add_argument("--check-rate-limit", action="store_true", help="send one probe request and exit")
    parser.add_argument("--wait-for-reset", action="store_true", help="wait politely on HTTP 429 until quota reopens")
    parser.add_argument("--probe-interval", type=int, default=300, help="seconds between quota probes when waiting")
    args = parser.parse_args()

    if args.check_rate_limit:
        ok, msg = probe_api(load_api_key())
        print(f"Rate-limit probe ({MODEL}): {'OPEN' if ok else 'BLOCKED'} -- {msg}")
        raise SystemExit(0 if ok else 2)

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
    cache = populate_cache(
        items,
        by_id,
        min_interval=args.min_interval,
        max_batch_size=args.batch_size,
        max_prompt_tokens=args.max_prompt_tokens,
        wait_for_reset=args.wait_for_reset,
        probe_interval=args.probe_interval,
    )
    clean_count = sum(1 for k in items if not cache[k]["fallback"])
    print(f"GLM masks ready: {clean_count}/{len(items)} clean", flush=True)

    # 2. Evaluate ALL 8 app methods (including the promoted app LTR model) on Core-masked Test 1 (cutoff=2020)
    eng2020 = cut_engine(papers, 2020)
    ids2020 = set(eng2020.ids)
    ltr_app = LTRModel.load(ROOT / "artifacts/ltr_model.pkl")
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
        methods = run_task(eng2020, seeds, hidden, ltr_app)
        core_test1_obs.append({
            "source": p["id"],
            "year": p["year"],
            "seeds": seeds,
            "targets": sorted(hidden),
            "methods": methods,
        })
    core_summary, core_paired = summarize_tasks(core_test1_obs)

    # 3. Masking strategy ablation across all 6 training regimes (using cached GLM 5.3 Flash core sets)
    rand_abc, rand_ab, core_only, auth_only, core_sets = {}, {}, {}, {}, {}
    masked_counts, author_counts = {}, {}
    for cutoff in TRAIN_CUTOFFS:
        engine = cut_engine(without_test3, cutoff)
        last = min(cutoff + WINDOW, 2020)
        ids = set(engine.ids)
        c_tasks = []
        for p in without_test3:
            if not cutoff < year(p) <= last:
                continue
            refs = sorted(ids & set(p.get("references", [])))
            if len(refs) >= 6:
                key, _ = task_key(p["id"], refs)
                h = set(cache[key]["hidden"])
                core_sets[(cutoff, p["id"])] = h
                c_tasks.append((p["id"], sorted(set(refs) - h), h))
        r3 = list(masked_tasks(without_test3, engine, cutoff, last, MASKS))
        r2 = list(masked_tasks(without_test3, engine, cutoff, last, MASKS[:2]))
        au = list(author_tasks(without_test3, engine, cutoff, last))
        masked_counts[cutoff] = len(c_tasks)
        author_counts[cutoff] = len(au)
        rand_abc[cutoff] = [(pid, *candidates(engine, seeds), set(targets)) for pid, seeds, targets, _ in r3]
        rand_ab[cutoff] = [(pid, *candidates(engine, seeds), set(targets)) for pid, seeds, targets, _ in r2]
        core_only[cutoff] = [(pid, *candidates(engine, seeds), set(targets)) for pid, seeds, targets in c_tasks]
        auth_only[cutoff] = [(name, *candidates(engine, seeds), set(targets)) for name, seeds, targets in au]

    def fit_variant(task_rows, core_pos_weight=1.0):
        x = np.vstack([with_ranks(feat) for _, _, _, feat, _, _ in task_rows])
        y = np.concatenate([[pid in targets for pid in ids] for _, _, ids, _, targets, _ in task_rows])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        if core_pos_weight != 1.0:
            w = np.concatenate([
                [
                    core_pos_weight if (pid in targets and pid in core_sets.get((c, src), set())) else 1.0
                    for pid in ids
                ]
                for c, src, ids, _, targets, is_masked in task_rows
            ])
            model.fit(x, y, logisticregression__sample_weight=w)
        else:
            model.fit(x, y)
        return model

    def gather(cutoffs, r_dict, include_core):
        rows = []
        for c in cutoffs:
            if r_dict is not None:
                for src, ids, feat, t in r_dict[c]:
                    rows.append((c, src, ids, feat, t, True))
            if include_core:
                for src, ids, feat, t in core_only[c]:
                    rows.append((c, src, ids, feat, t, True))
            for src, ids, feat, t in auth_only[c]:
                rows.append((c, src, ids, feat, t, False))
        return rows

    early = [c for c in TRAIN_CUTOFFS if c + WINDOW <= VALIDATION_CUTOFF]
    all_c = list(TRAIN_CUTOFFS)

    # Validation sets at cutoff 2018 (single random mask "a" + author; and single core mask + author)
    eng2018 = cut_engine(without_test3, VALIDATION_CUTOFF)
    val_r1 = [
        (*candidates(eng2018, seeds), set(targets), None)
        for _, seeds, targets, _ in masked_tasks(without_test3, eng2018, VALIDATION_CUTOFF, 2020, MASKS[:1])
    ]
    val_auth = [(ids, feat, t, None) for _, ids, feat, t in auth_only[VALIDATION_CUTOFF]]
    val_rand_tasks = val_r1 + val_auth
    val_core_tasks = [(ids, feat, t, None) for _, ids, feat, t in core_only[VALIDATION_CUTOFF]] + val_auth

    test1_rand = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    test2_auth = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    test3_obs = {t["source"]: t for t in json.loads((ROOT / "artifacts/random_split.json").read_text())["observations"]}
    fresh_2026 = json.loads((ROOT / "artifacts/temporal_recovery_fresh_2026.json").read_text())["observations"]
    assert len(test3_obs) == len(split)

    eng_full = cut_engine(without_test3, 2026)
    eng_2025 = cut_engine(papers, 2025)
    suite_tasks = {
        "test1_core": [(*candidates(eng2020, o["seeds"]), set(o["targets"]), None) for o in core_test1_obs],
        "test1_random": [(*candidates(eng2020, o["seeds"]), set(o["targets"]), None) for o in test1_rand],
        "test2_author": [(*candidates(eng2020, o["seeds"]), set(o["targets"]), None) for o in test2_auth],
        "test3_random_split": [(*candidates(eng_full, t["seeds"]), set(t["relevant"]), t["paper_id"]) for t in split],
        "fresh_2026": [(*candidates(eng_2025, o["seeds"]), set(o["targets"]), None) for o in fresh_2026],
    }

    variant_specs = (
        ("random_3", "Three uniform random masks (baseline)", rand_abc, False, 1.0),
        ("core_1", "One GLM 5.3 Flash core mask only", None, True, 1.0),
        ("mix_2r_1c", "Two random masks plus one core mask", rand_ab, True, 1.0),
        ("mix_3r_1c", "Three random masks plus one core mask", rand_abc, True, 1.0),
        ("random_3_core_w2", "Three random masks with 2x weight on core positives", rand_abc, False, 2.0),
        ("mix_2r_1c_core_w2", "Two random masks plus one core mask with 2x weight on core positives", rand_ab, True, 2.0),
    )

    ablation_raw = {}
    for vname, desc, r_dict, inc_core, boost in variant_specs:
        m_early = fit_variant(gather(early, r_dict, inc_core), core_pos_weight=boost)
        m_full = fit_variant(gather(all_c, r_dict, inc_core), core_pos_weight=boost)
        vr = score_ltr_on_tasks(m_early, val_rand_tasks)
        vc = score_ltr_on_tasks(m_early, val_core_tasks)
        scored = {sn: score_ltr_on_tasks(m_full, tasks) for sn, tasks in suite_tasks.items()}
        ablation_raw[vname] = {
            "description": desc,
            "val_random_ndcg": vr["ndcg"],
            "val_core_ndcg": vc["ndcg"],
            "weights": weights(m_full),
            "suites": scored,
            "mean_ndcg_5suites": float(np.mean([scored[sn]["ndcg"] for sn in suite_tasks])),
        }
        if vname == "mix_2r_1c_core_w2":
            with CORE_MODEL_PATH.open("wb") as handle:
                pickle.dump({"model": m_full, "signals": SIGNALS}, handle)

    base_v = ablation_raw["random_3"]
    mask_ablation = {}
    for vname, rec in ablation_raw.items():
        suites_pub = {}
        for sn, sc in rec["suites"].items():
            entry = {k: v for k, v in sc.items() if k != "per_task_ndcg"}
            if vname != "random_3":
                entry["minus_random_3"] = paired(sc["per_task_ndcg"], base_v["suites"][sn]["per_task_ndcg"])
            suites_pub[sn] = entry
        mask_ablation[vname] = {
            "description": rec["description"],
            "val_random_ndcg": rec["val_random_ndcg"],
            "val_core_ndcg": rec["val_core_ndcg"],
            "mean_ndcg_5suites": rec["mean_ndcg_5suites"],
            "weights": rec["weights"],
            "suites": suites_pub,
        }

    result = {
        "model": MODEL,
        "selected_regime": "mix_2r_1c_core_w2",
        "selected_description": mask_ablation["mix_2r_1c_core_w2"]["description"],
        "unique_pairs": len(items),
        "clean_llm_selections": clean_count,
        "fallbacks": len(items) - clean_count,
        "train_masked_tasks_per_cutoff": masked_counts,
        "train_author_tasks_per_cutoff": author_counts,
        "diagnostics_test1": mask_diagnostics(papers, cache),
        "test1_core": {
            "cutoff_year": 2020,
            "tasks": len(core_test1_obs),
            "hidden_edges": sum(len(o["targets"]) for o in core_test1_obs),
            "summary": core_summary,
            "paired": core_paired,
        },
        "mask_ablation": mask_ablation,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"\nSaved {OUT_PATH} in {result['elapsed_seconds']}s")
    print("\n=== Test 1 Core-masked (214 tasks, app LTR = mix_2r_1c_core_w2) ===")
    for m in (*BASELINES, "ltr"):
        row = core_summary[m]
        print(f"  {m:12s} nDCG={row['ndcg']:.4f}  Hit@10={row['hit']:.4f}  Recall={row['recall']:.4f}  MAP={row['map']:.4f}")
    print("\n=== Masking strategy ablation (nDCG@10 across 5 suites) ===")
    for vname, rec in mask_ablation.items():
        vals = [rec["suites"][sn]["ndcg"] for sn in suite_tasks]
        print(
            f"  {vname:18s} val_r={rec['val_random_ndcg']:.4f} val_c={rec['val_core_ndcg']:.4f} | "
            + " ".join(f"{v:.4f}" for v in vals)
            + f" | avg5={rec['mean_ndcg_5suites']:.4f}"
        )


if __name__ == "__main__":
    main()
