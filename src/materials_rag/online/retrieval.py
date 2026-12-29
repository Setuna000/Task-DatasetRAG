from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "using", "used", "based", "data", "dataset", "datasets", "database",
    "databases", "model", "models", "learning", "machine", "prediction", "predict",
    "predicting", "materials", "material", "properties", "property", "study", "paper",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2 and t not in _STOPWORDS]


def norm_name(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(
        r"\b(the|dataset|datasets|database|databases|db|repository|project|archive|collection|benchmark|library)\b",
        " ",
        s,
    )
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def extract_acronyms(s: str) -> List[str]:
    return [m.lower() for m in re.findall(r"\(([A-Za-z0-9][A-Za-z0-9._-]{1,20})\)", s or "")]


def clean_paper_title(paper_id: str) -> str:
    return re.sub(r"^\d+_", "", paper_id or "").strip()


class SimpleBM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.tfs = [Counter(d) for d in docs]
        df: Counter = Counter()
        for tf in self.tfs:
            for tok in tf:
                df[tok] += 1
        self.idf = {tok: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}

    def score_all(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        q_set = Counter(query_tokens)
        for tok, qf in q_set.items():
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.tfs):
                tf = tf_map.get(tok, 0)
                if tf <= 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / max(1.0, self.avgdl)))
                scores[i] += qf * idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class Grounder:
    """Deterministic multi-tier canonical entity grounder for draft verification."""

    def __init__(self, active_datasets: List[Dict[str, Any]], ds_by_id: Dict[str, Dict[str, Any]]) -> None:
        self.ds_by_id = ds_by_id
        self.exact_idx: Dict[str, List[str]] = {}
        self.norm_idx: Dict[str, List[str]] = {}
        self.compact_idx: Dict[str, List[str]] = {}
        self.acro_idx: Dict[str, List[str]] = {}

        for r in active_datasets:
            eid = r["entity_id"]
            cands = [r["canonical_title"]] + list(r.get("aliases") or [])
            for c in cands:
                cl = (c or "").strip().lower()
                if cl:
                    self.exact_idx.setdefault(cl, []).append(eid)
                cn = norm_name(c)
                if cn and len(cn) >= 2:
                    self.norm_idx.setdefault(cn, []).append(eid)
                    comp = cn.replace(" ", "")
                    if len(comp) >= 3:
                        self.compact_idx.setdefault(comp, []).append(eid)
                for ac in extract_acronyms(c):
                    if len(ac) >= 2:
                        self.acro_idx.setdefault(ac, []).append(eid)
                        ac_comp = re.sub(r"[^a-z0-9]+", "", ac)
                        if len(ac_comp) >= 3:
                            self.compact_idx.setdefault(ac_comp, []).append(eid)

    def _pick_best(self, eids: List[str]) -> str:
        return sorted(
            set(eids),
            key=lambda e: (
                0 if "base" in (self.ds_by_id[e].get("granularity_tags") or []) else 1,
                -int(self.ds_by_id[e].get("doc_count", 0)),
            ),
        )[0]

    def ground(self, name: str) -> Tuple[Optional[str], str]:
        nl = (name or "").strip().lower()
        if not nl:
            return None, "none"
        if nl in self.exact_idx:
            return self._pick_best(self.exact_idx[nl]), "exact"
        nn = norm_name(name)
        if nn and nn in self.norm_idx:
            return self._pick_best(self.norm_idx[nn]), "norm"
        main_part = re.sub(r"\([^)]*\)", "", name).strip()
        mn = norm_name(main_part)
        if mn and mn in self.norm_idx:
            return self._pick_best(self.norm_idx[mn]), "main_norm"
        for ac in extract_acronyms(name):
            if ac in self.exact_idx:
                return self._pick_best(self.exact_idx[ac]), "acro_exact"
            if ac in self.acro_idx:
                return self._pick_best(self.acro_idx[ac]), "acro"
            ac_comp = re.sub(r"[^a-z0-9]+", "", ac)
            if ac_comp in self.compact_idx:
                return self._pick_best(self.compact_idx[ac_comp]), "acro_compact"
        if nl in self.acro_idx:
            return self._pick_best(self.acro_idx[nl]), "acro_direct"
        comp = nn.replace(" ", "")
        if len(comp) >= 4 and comp in self.compact_idx:
            return self._pick_best(self.compact_idx[comp]), "compact"
        if comp.endswith("lib") and comp[:-3] in self.compact_idx:
            return self._pick_best(self.compact_idx[comp[:-3]]), "lib_strip"
        if comp.endswith("db") and len(comp) >= 6 and comp[:-2] in self.compact_idx:
            return self._pick_best(self.compact_idx[comp[:-2]]), "db_strip"
        return None, "none"


class PrecedentKnowledgeBase:
    """
    In-memory online index for MaterialsRAG v2 (G5 Final):
      - All 849 active entities are eligible directly (no online Tier-1/2/3 gating)
      - Paper-level hybrid retrieval (BM25 + max task cosine RRF -> Top-M precedent papers)
      - Local peer consensus voting over all active entities (no lineage rollup)
      - Top-10 evidence cards ranked by vote
      - Non-destructive draft hallucination audit
    Offline lineage relations are NOT consumed online in G5.
    """

    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = Path(kb_dir)
        self.datasets = json.loads((self.kb_dir / "datasets.json").read_text(encoding="utf-8"))
        self.mentions = json.loads((self.kb_dir / "dataset_mentions.json").read_text(encoding="utf-8"))
        self.ds_ids_all = json.loads((self.kb_dir / "ds_ids.json").read_text(encoding="utf-8"))
        self.ds_vecs = np.load(self.kb_dir / "ds_vecs.npy")
        self.task_vecs = np.load(self.kb_dir / "task_vecs.npy")

        self.ds_by_id: Dict[str, Dict[str, Any]] = {r["entity_id"]: r for r in self.datasets}
        self.ds_idx_by_id: Dict[str, int] = {eid: i for i, eid in enumerate(self.ds_ids_all)}
        self.active_datasets = [
            r for r in self.datasets if not r.get("is_family_anchor") and int(r.get("mention_count", 0)) > 0
        ]
        self.active_ids = sorted(r["entity_id"] for r in self.active_datasets)
        self.active_set: Set[str] = set(self.active_ids)

        self.mentions_by_ds: Dict[str, List[int]] = {}
        self.mentions_by_paper: Dict[str, List[int]] = {}
        for idx, m in enumerate(self.mentions):
            self.mentions_by_ds.setdefault(m["entity_id"], []).append(idx)
            self.mentions_by_paper.setdefault(m["paper_id"], []).append(idx)

        # Paper-level BM25 over the 449-paper corpus
        self.paper_ids = sorted(self.mentions_by_paper.keys())
        paper_bm25_docs: List[List[str]] = []
        for pid in self.paper_ids:
            parts = [clean_paper_title(pid), clean_paper_title(pid)]
            for mi in self.mentions_by_paper[pid]:
                m = self.mentions[mi]
                parts.append(m.get("task_description") or "")
                parts.extend(m.get("keywords") or [])
            paper_bm25_docs.append(tokenize(" ".join(parts)))
        self.paper_bm25 = SimpleBM25(paper_bm25_docs)

        # Entity BM25 over ALL active entities (G5: no clean-entity filtering)
        entity_bm25_docs: List[List[str]] = []
        for eid in self.active_ids:
            r = self.ds_by_id[eid]
            m_idxs = self.mentions_by_ds.get(eid, [])[:6]
            kws = [kw for mi in m_idxs for kw in (self.mentions[mi].get("keywords") or [])]
            tasks = [(self.mentions[mi].get("task_description") or "") for mi in m_idxs]
            blob = " ".join([
                r["canonical_title"],
                r["canonical_title"],
                r["family"],
                " ".join(r.get("aliases") or []),
                r.get("canonical_description") or "",
                " ".join(kws),
                " ".join(tasks),
            ])
            entity_bm25_docs.append(tokenize(blob))
        self.entity_bm25 = SimpleBM25(entity_bm25_docs)

        # Grounder covers all 849 active entities so draft verification is complete
        self.grounder = Grounder(self.active_datasets, self.ds_by_id)

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "papers": len(self.paper_ids),
            "active_datasets": len(self.active_ids),
            "community_reused_doc_ge_2": sum(
                1 for eid in self.active_ids if int(self.ds_by_id[eid].get("doc_count", 0)) >= 2
            ),
            "single_paper_entities": sum(
                1 for eid in self.active_ids if int(self.ds_by_id[eid].get("doc_count", 0)) == 1
            ),
            "mentions": len(self.mentions),
        }

    def build_evidence_package(
        self,
        query: str,
        query_vec: np.ndarray,
        draft: List[str],
        precedent_papers: int = 15,
        show_papers: int = 5,
        total_cards: int = 10,
    ) -> Dict[str, Any]:
        q_toks = tokenize(query)

        # 2a. Paper-level hybrid RRF retrieval
        pb_scores = self.paper_bm25.score_all(q_toks)
        pb_order = np.argsort(-pb_scores)
        pb_rank = {self.paper_ids[int(pos)]: rk for rk, pos in enumerate(pb_order, start=1) if pb_scores[int(pos)] > 0}

        task_sims = self.task_vecs @ query_vec
        ds_sims = self.ds_vecs @ query_vec

        pd_scores = {pid: float(np.max(task_sims[self.mentions_by_paper[pid]])) for pid in self.paper_ids}
        pd_order = sorted(self.paper_ids, key=lambda p: -pd_scores[p])
        pd_rank = {pid: rk for rk, pid in enumerate(pd_order, start=1)}

        p_rrf = {
            pid: (1.0 / (60.0 + pb_rank[pid]) if pid in pb_rank else 0.0) + (1.0 / (60.0 + pd_rank[pid]))
            for pid in self.paper_ids
        }
        top_papers = sorted(self.paper_ids, key=lambda p: -p_rrf[p])[:precedent_papers]

        # Entity hybrid RRF over ALL active entities
        eb_scores = self.entity_bm25.score_all(q_toks)
        eb_order = np.argsort(-eb_scores)
        eb_rank = {
            self.active_ids[int(pos)]: rk
            for rk, pos in enumerate(eb_order, start=1)
            if eb_scores[int(pos)] > 0
        }
        ent_sims: Dict[str, float] = {}
        for eid in self.active_ids:
            ds_s = float(ds_sims[self.ds_idx_by_id[eid]])
            m_idxs = self.mentions_by_ds.get(eid, [])
            t_s = float(np.max(task_sims[m_idxs])) if m_idxs else 0.0
            ent_sims[eid] = max(ds_s, t_s)
        ent_order = sorted(self.active_ids, key=lambda e: -ent_sims[e])
        ent_rank = {e: rk for rk, e in enumerate(ent_order, start=1)}
        e_rrf = {
            e: (1.0 / (60.0 + eb_rank[e]) if e in eb_rank else 0.0) + (1.0 / (60.0 + ent_rank[e]))
            for e in self.active_ids
        }

        # 2b. Local precedent consensus voting (NO lineage rollup in G5)
        vote: Dict[str, float] = Counter()
        direct_papers_cnt: Dict[str, int] = Counter()

        for rk, pid in enumerate(top_papers, start=1):
            w_p = (1.0 / math.log2(rk + 1.0)) * max(0.1, pd_scores[pid])
            used_eids = {
                self.mentions[mi]["entity_id"]
                for mi in self.mentions_by_paper[pid]
                if self.mentions[mi]["entity_id"] in self.active_set
            }
            for eid in used_eids:
                vote[eid] += w_p
                direct_papers_cnt[eid] += 1

        for rk, eid in enumerate(sorted(self.active_ids, key=lambda e: -e_rrf[e])[:8], start=1):
            vote[eid] += 0.35 / math.log2(rk + 1.0)

        # Select Top-N evidence cards from all active entities by vote
        def card_sort_key(e: str) -> Tuple[float, int]:
            return (-vote.get(e, 0.0), -int(self.ds_by_id[e].get("doc_count", 0)))

        selected = sorted(vote.keys(), key=card_sort_key)[:total_cards]
        if len(selected) < total_cards:
            for e in sorted(self.active_ids, key=lambda e: (-vote.get(e, 0.0), -ent_sims.get(e, 0.0), e)):
                if e not in selected:
                    selected.append(e)
                if len(selected) >= total_cards:
                    break
        top_lit_ids = selected[:total_cards]

        # 2c. Non-destructive Draft Audit (no lineage corroboration in G5)
        draft_audit = []
        draft_grounded_ids: Set[str] = set()
        for idx, dname in enumerate(draft, start=1):
            eid, how = self.grounder.ground(dname)
            if eid:
                draft_grounded_ids.add(eid)
                r = self.ds_by_id[eid]
                draft_audit.append({
                    "rank": idx,
                    "draft_name": dname,
                    "status": "VERIFIED",
                    "entity_id": eid,
                    "canonical_title": r["canonical_title"],
                    "corpus_papers": int(r.get("doc_count", 0)),
                    "granularity": ",".join(r.get("granularity_tags") or ["base"]),
                    "direct_precedents": direct_papers_cnt.get(eid, 0),
                    "match_type": how,
                })
            else:
                draft_audit.append({
                    "rank": idx,
                    "draft_name": dname,
                    "status": "UNVERIFIED",
                    "entity_id": None,
                })

        # Top-5 precedent paper co-usage bundles (direct active entities, no lineage rollup)
        precedent_paper_summaries = []
        for pid in top_papers:
            bundle = []
            seen_b: Set[str] = set()
            for mi in self.mentions_by_paper[pid]:
                eid = self.mentions[mi]["entity_id"]
                if eid in self.active_set and eid not in seen_b:
                    seen_b.add(eid)
                    bundle.append(self.ds_by_id[eid]["canonical_title"])
            if bundle:
                precedent_paper_summaries.append({
                    "rank": len(precedent_paper_summaries) + 1,
                    "paper_title": clean_paper_title(pid)[:130],
                    "dense_sim": round(pd_scores[pid], 3),
                    "datasets": bundle,
                })
            if len(precedent_paper_summaries) >= show_papers:
                break

        # Evidence cards (G5 fields; no lineage metadata)
        evidence_cards = []
        for rk, eid in enumerate(top_lit_ids, start=1):
            r = self.ds_by_id[eid]
            m_idxs = self.mentions_by_ds.get(eid, [])
            best_task = ""
            if m_idxs:
                best_mi = m_idxs[int(np.argmax(task_sims[m_idxs]))]
                m = self.mentions[best_mi]
                best_task = f"[{m.get('usage_role', '')}] {(m.get('task_description') or '')[:165]}"
            evidence_cards.append({
                "rank": rk,
                "entity_id": eid,
                "canonical_title": r["canonical_title"],
                "family": r["family"],
                "tier_label": (
                    "COMMUNITY_REUSED"
                    if int(r.get("doc_count", 0)) >= 2
                    else "SINGLE_PAPER_ENTITY"
                ),
                "granularity": ",".join(r.get("granularity_tags") or ["base"]),
                "corpus_papers": int(r.get("doc_count", 0)),
                "direct_precedents": direct_papers_cnt.get(eid, 0),
                "in_draft": eid in draft_grounded_ids,
                "desc": re.sub(r"\s+", " ", (r.get("canonical_description") or "")).strip()[:165],
                "best_task": best_task,
            })

        return {
            "draft_audit": draft_audit,
            "precedent_papers": precedent_paper_summaries,
            "evidence_cards": evidence_cards,
        }
