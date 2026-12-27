"""
T5.4: Chunk Ranking - Xep hang chunks theo relevance score

Tieu chi xep hang:
1. So luong seed entities duoc de cap trong chunk
2. So luong non-seed entities lien quan
3. Co evidence ho tro relation khong
4. Text overlap voi cau hoi (BM25-like)
"""

import os
import re
import sys
import math
import json
from pathlib import Path
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass
from collections import Counter

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from neo4j import GraphDatabase

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")


@dataclass
class RankedChunk:
    chunk_id: str
    text: str
    score: float
    seed_mentions: int      # So seed entities duoc de cap
    entity_mentions: int    # Tong so entities duoc de cap
    has_evidence: bool      # Co evidence ho tro khong
    relevance_detail: Dict  # Chi tiet tinh diem
    source: str = "graph"   # graph, fulltext, or both


class ChunkRanker:
    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER,
                 password: str = NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def rank_chunks(self, chunk_ids: List[str], seeds: List[Dict],
                    question: str = "", top_k: int = 5,
                    verbose: bool = False,
                    use_fulltext_fallback: bool = True) -> List[RankedChunk]:
        """Rank graph candidates and optionally add corpus-wide lexical candidates.

        The fallback is deliberately deterministic BM25-like scoring over the local
        chunk file; it does not require embeddings or a new Neo4j index.
        """
        graph_ids = list(dict.fromkeys(chunk_ids or []))
        fallback = self._load_fulltext_candidates(question, exclude=set()) \
            if use_fulltext_fallback and question else []
        candidate_ids = list(dict.fromkeys(graph_ids + [c['chunk_id'] for c in fallback]))
        if not candidate_ids:
            return []

        if verbose:
            print(f"\n[Chunk Ranking] Ranking {len(candidate_ids)} candidates "
                  f"({len(graph_ids)} graph, {len(fallback)} fulltext)...")

        seed_ids = {s.get('id') for s in seeds if s.get('id')}
        fallback_by_id = {c['chunk_id']: c for c in fallback}
        with self.driver.session() as session:
            chunks_data = self._get_chunks_with_mentions(session, candidate_ids, seed_ids)
            evidence_chunks = self._get_evidence_chunks(session, candidate_ids)

        ranked = []
        for chunk_id, data in chunks_data.items():
            score, detail = self._calculate_score(data, seed_ids, evidence_chunks, question)
            source = 'both' if chunk_id in graph_ids and chunk_id in fallback_by_id \
                else ('graph' if chunk_id in graph_ids else 'fulltext')
            if chunk_id in fallback_by_id:
                ft = fallback_by_id[chunk_id]
                score += ft['score']
                detail['fulltext_score'] = ft['score']
                detail['total'] = score
            ranked.append(RankedChunk(
                chunk_id=chunk_id, text=data.get('text', ''), score=score,
                seed_mentions=data.get('seed_count', 0),
                entity_mentions=data.get('entity_count', 0),
                has_evidence=chunk_id in evidence_chunks,
                relevance_detail=detail, source=source
            ))

        # A fallback-only chunk may not yet have graph mention rows, but must remain usable.
        by_id = {r.chunk_id: r for r in ranked}
        for item in fallback:
            if item['chunk_id'] in by_id:
                continue
            ranked.append(RankedChunk(
                chunk_id=item['chunk_id'], text=item['text'], score=item['score'],
                seed_mentions=0, entity_mentions=0, has_evidence=False,
                relevance_detail={'fulltext_score': item['score'], 'total': item['score']},
                source='fulltext'
            ))
        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked[:top_k]

    def _load_fulltext_candidates(self, question: str, exclude: Set[str], limit: int = 20) -> List[Dict]:
        """Search all local chunks using a small BM25-like lexical score."""
        path = Path(__file__).resolve().parent / 'workspace' / 'graph_bfs' / 'chunks.json'
        try:
            chunks = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return []
        query = set(self._tokenize(question))
        if not query:
            return []
        scored = []
        for chunk in chunks:
            cid = chunk.get('chunk_id', chunk.get('id', ''))
            if not cid or cid in exclude:
                continue
            terms = self._tokenize(chunk.get('text', ''))
            if not terms:
                continue
            counts = Counter(terms)
            raw_score = sum((1 + math.log1p(counts[t])) for t in query if counts[t])
            # Normalize lexical score to the same practical scale as graph features.
            score = min(6.0, raw_score / max(1.0, len(query)) * 3.0)
            # Reward exact multi-word phrases without letting common words dominate.
            if any(folded in self._fold_text(chunk.get('text', '')) for folded in
                   [self._fold_text(question)] if len(folded) > 8):
                score = min(6.0, score + 1.5)
            if score > 0:
                scored.append({'chunk_id': cid, 'text': chunk.get('text', ''), 'score': score})
        scored.sort(key=lambda x: x['score'], reverse=True)
        return scored[:limit]

    def _fold_text(self, text: str) -> str:
        return re.sub(r'\\s+', ' ', text.casefold()).strip()

    def _get_chunks_with_mentions(self, session, chunk_ids: List[str],
                                   seed_ids: Set[str]) -> Dict:
        """Lay chunks va dem mentions"""
        result = session.run("""
            MATCH (c:Chunk)
            WHERE c.chunk_id IN $ids
            OPTIONAL MATCH (c)-[:HAS_MENTION]->(m:Mention)-[:REFERS_TO]->(e:Entity)
            RETURN c.chunk_id AS chunk_id,
                   c.text AS text,
                   collect(DISTINCT e.entity_id) AS entity_ids,
                   collect(DISTINCT e.canonical_name) AS entity_names
        """, ids=chunk_ids)

        chunks_data = {}
        for record in result:
            chunk_id = record['chunk_id']
            entity_ids = [eid for eid in record['entity_ids'] if eid]

            seed_count = sum(1 for eid in entity_ids if eid in seed_ids)

            chunks_data[chunk_id] = {
                'text': record['text'] or '',
                'entity_ids': entity_ids,
                'entity_names': record['entity_names'],
                'entity_count': len(entity_ids),
                'seed_count': seed_count
            }

        return chunks_data

    def _get_evidence_chunks(self, session, chunk_ids: List[str]) -> Set[str]:
        """Lay danh sach chunks co evidence"""
        result = session.run("""
            MATCH (v:Evidence)-[:IN_CHUNK]->(c:Chunk)
            WHERE c.chunk_id IN $ids
            RETURN DISTINCT c.chunk_id AS chunk_id
        """, ids=chunk_ids)

        return {record['chunk_id'] for record in result}

    def _calculate_score(self, chunk_data: Dict, seed_ids: Set[str],
                         evidence_chunks: Set[str], question: str) -> Tuple[float, Dict]:
        """
        Tinh diem relevance cho chunk

        Weights:
        - Seed mentions: 3.0 per seed
        - Other entity mentions: 1.0 per entity
        - Has evidence: +2.0 bonus
        - Text similarity: 0-2.0 based on term overlap
        """
        detail = {}

        # 1. Seed mention score (weight = 3.0)
        seed_score = chunk_data.get('seed_count', 0) * 3.0
        detail['seed_score'] = seed_score

        # 2. Entity mention score (weight = 1.0, cap at 5)
        entity_count = chunk_data.get('entity_count', 0)
        entity_score = min(entity_count, 5) * 1.0
        detail['entity_score'] = entity_score

        # 3. Evidence bonus (weight = 2.0)
        chunk_id = chunk_data.get('chunk_id', '')
        # Check if this chunk has evidence
        evidence_score = 2.0 if any(
            cid in evidence_chunks for cid in [chunk_id] + list(seed_ids)
        ) else 0.0
        detail['evidence_score'] = evidence_score

        # 4. Text similarity score (simple term overlap)
        text_score = self._text_similarity(question, chunk_data.get('text', ''))
        detail['text_score'] = text_score

        # Total score
        total = seed_score + entity_score + evidence_score + text_score
        detail['total'] = total

        return total, detail

    def _text_similarity(self, question: str, chunk_text: str) -> float:
        """
        Tinh do tuong dong van ban don gian (term overlap)
        Score: 0-2.0
        """
        if not question or not chunk_text:
            return 0.0

        # Tokenize
        q_terms = set(self._tokenize(question.lower()))
        c_terms = set(self._tokenize(chunk_text.lower()))

        if not q_terms:
            return 0.0

        # Overlap ratio
        overlap = len(q_terms & c_terms)
        ratio = overlap / len(q_terms)

        # Scale to 0-2.0
        return min(ratio * 2.0, 2.0)

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize van ban tieng Viet"""
        # Giu lai chu va so
        tokens = re.findall(r'[\w]+', text, re.UNICODE)
        # Bo stopwords co ban
        stopwords = {'la', 'cua', 'va', 'trong', 'co', 'duoc', 'cho', 'nhu',
                     'thi', 'ma', 'se', 'da', 'dang', 'voi', 'tu', 'den',
                     'là', 'của', 'và', 'trong', 'có', 'được', 'cho', 'như',
                     'thì', 'mà', 'sẽ', 'đã', 'đang', 'với', 'từ', 'đến'}
        return [t for t in tokens if len(t) > 1 and t not in stopwords]


# =============================================================================
# Convenience Function
# =============================================================================

def rank_chunks(chunk_ids: List[str], seeds: List[Dict],
                question: str = "", top_k: int = 5,
                verbose: bool = False) -> List[RankedChunk]:
    """
    Convenience function de xep hang chunks

    Usage:
        ranked = rank_chunks(chunk_ids, seeds, question, top_k=5)
    """
    ranker = ChunkRanker()
    try:
        return ranker.rank_chunks(chunk_ids, seeds, question, top_k, verbose)
    finally:
        ranker.close()


# =============================================================================
# Test
# =============================================================================

def test_chunk_ranking():
    """Test chunk ranking"""
    from entity_linker import link_entities
    from query_classifier import classify_query
    from graph_traversal import traverse_graph

    test_questions = [
        "Tư tưởng Hồ Chí Minh là gì?",
        "Những đặc điểm của tư tưởng Hồ Chí Minh?",
        "Trình bày về Đảng Cộng sản Việt Nam?",
    ]

    print("=" * 70)
    print("T5.4: TEST CHUNK RANKING")
    print("=" * 70)

    ranker = ChunkRanker()

    try:
        for i, question in enumerate(test_questions, 1):
            print(f"\n[{i}] {question}")
            print("-" * 60)

            # Step 1: Link entities
            seeds = link_entities(question, max_seeds=4)
            print(f"Seeds: {[s['name'] for s in seeds]}")

            # Step 2: Classify query
            qclass = classify_query(question, seeds)
            print(f"Type: {qclass.type} ({qclass.name})")

            # Step 3: Traverse
            result = traverse_graph(qclass.type, seeds)
            chunk_ids = [c['id'] for c in result.chunks]
            print(f"Chunks from traversal: {len(chunk_ids)}")

            if not chunk_ids:
                print("  No chunks to rank")
                continue

            # Step 4: Rank chunks
            ranked = ranker.rank_chunks(
                chunk_ids, seeds, question, top_k=3, verbose=False
            )

            print(f"\nTop {len(ranked)} ranked chunks:")
            for j, r in enumerate(ranked, 1):
                print(f"\n  [{j}] {r.chunk_id} (score={r.score:.2f})")
                print(f"      Seeds: {r.seed_mentions}, Entities: {r.entity_mentions}, "
                      f"Evidence: {r.has_evidence}")
                print(f"      Detail: seed={r.relevance_detail['seed_score']:.1f}, "
                      f"entity={r.relevance_detail['entity_score']:.1f}, "
                      f"evidence={r.relevance_detail['evidence_score']:.1f}, "
                      f"text={r.relevance_detail['text_score']:.2f}")
                print(f"      Text: {r.text[:100]}...")

    finally:
        ranker.close()

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_chunk_ranking()
