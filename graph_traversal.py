"""
T5.3: Graph Traversal - Duyet do thi theo loai cau hoi

Chien luoc:
- A (Definition): Properties + relations truc tiep cua entity
- B (Two-Entity): shortestPath giua 2 entities
- C (Listing): Expand 1-hop tu seed
- D (Causal): Follow CAUSES/LEADS_TO/INFLUENCES relations
- E (Overview): BFS 2-hop tu seeds
- F (Out-of-scope): Khong duyet
"""

import os
import sys
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from neo4j import GraphDatabase

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# Relation types for causal traversal
CAUSAL_RELATIONS = ["CAUSES", "LEADS_TO", "INFLUENCES", "RESULTS_IN"]


@dataclass
class TraversalResult:
    entities: List[Dict]      # Entities found
    relations: List[Dict]     # Relations found
    chunks: List[Dict]        # Relevant chunks
    query_type: str           # A-F
    traversal_method: str     # Method used


class GraphTraverser:
    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER,
                 password: str = NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    # =========================================================================
    # Type A: Definition - Properties + direct relations
    # =========================================================================
    def traverse_definition(self, session, seeds: List[Dict]) -> TraversalResult:
        """Lay thong tin dinh nghia cua entity"""
        entities = []
        relations = []
        chunk_ids = set()

        for seed in seeds[:2]:  # Max 2 seeds for definition
            entity_id = seed.get('id')
            if not entity_id:
                continue

            # Get entity with its properties
            # Schema: Entity <-[:REFERS_TO]- Mention <-[:HAS_MENTION]- Chunk
            result = session.run("""
                MATCH (e:Entity {entity_id: $eid})
                OPTIONAL MATCH (e)-[r:RELATION]->(other:Entity)
                OPTIONAL MATCH (e)<-[:REFERS_TO]-(m:Mention)<-[:HAS_MENTION]-(c:Chunk)
                RETURN e, collect(DISTINCT {
                    type: r.type,
                    target: other.canonical_name,
                    target_type: other.type
                }) AS rels,
                collect(DISTINCT c.chunk_id) AS chunks
            """, eid=entity_id)

            record = result.single()
            if record:
                e = record['e']
                entities.append({
                    'id': e['entity_id'],
                    'name': e['canonical_name'],
                    'type': e['type'],
                    'description': e.get('description', '')
                })

                for rel in record['rels']:
                    if rel['target']:
                        relations.append(rel)

                chunk_ids.update(record['chunks'])

        chunks = self._get_chunks(session, list(chunk_ids)[:10])

        return TraversalResult(
            entities=entities,
            relations=relations,
            chunks=chunks,
            query_type="A",
            traversal_method="definition"
        )

    # =========================================================================
    # Type B: Two-Entity - Shortest path between entities
    # =========================================================================
    def traverse_two_entity(self, session, seeds: List[Dict]) -> TraversalResult:
        """Tim duong di ngan nhat giua 2 entities"""
        if len(seeds) < 2:
            return self.traverse_overview(session, seeds)

        entities = []
        relations = []
        chunk_ids = set()

        seed1_id = seeds[0].get('id')
        seed2_id = seeds[1].get('id')

        # Find shortest path
        result = session.run("""
            MATCH (a:Entity {entity_id: $id1}), (b:Entity {entity_id: $id2})
            MATCH path = shortestPath((a)-[:RELATION*..5]-(b))
            UNWIND nodes(path) AS n
            UNWIND relationships(path) AS r
            WITH collect(DISTINCT n) AS nodes, collect(DISTINCT r) AS rels
            UNWIND nodes AS node
            OPTIONAL MATCH (node)<-[:REFERS_TO]-(m:Mention)<-[:HAS_MENTION]-(c:Chunk)
            RETURN nodes, rels, collect(DISTINCT c.chunk_id) AS chunks
        """, id1=seed1_id, id2=seed2_id)

        record = result.single()
        if record:
            for n in record['nodes']:
                if 'Entity' in n.labels:
                    entities.append({
                        'id': n['entity_id'],
                        'name': n['canonical_name'],
                        'type': n['type']
                    })

            for r in record['rels']:
                relations.append({
                    'type': r.type,
                    'source': r.start_node['canonical_name'] if 'canonical_name' in r.start_node else '',
                    'target': r.end_node['canonical_name'] if 'canonical_name' in r.end_node else ''
                })

            chunk_ids.update(record['chunks'])
        else:
            # No path found, fallback to getting both entities separately
            return self.traverse_overview(session, seeds)

        chunks = self._get_chunks(session, list(chunk_ids)[:15])

        return TraversalResult(
            entities=entities,
            relations=relations,
            chunks=chunks,
            query_type="B",
            traversal_method="shortestPath"
        )

    # =========================================================================
    # Type C: Listing - Expand 1-hop from seed
    # =========================================================================
    def traverse_listing(self, session, seeds: List[Dict]) -> TraversalResult:
        """Expand 1-hop de liet ke cac entities lien quan"""
        entities = []
        relations = []
        chunk_ids = set()
        seen_entities = set()

        for seed in seeds[:2]:
            entity_id = seed.get('id')
            if not entity_id:
                continue

            # 1-hop expansion
            result = session.run("""
                MATCH (e:Entity {entity_id: $eid})
                OPTIONAL MATCH (e)-[r:RELATION]-(neighbor:Entity)
                OPTIONAL MATCH (e)<-[:REFERS_TO]-(m:Mention)<-[:HAS_MENTION]-(c:Chunk)
                RETURN e,
                    collect(DISTINCT {
                        neighbor: neighbor,
                        rel_type: r.type,
                        direction: CASE WHEN startNode(r) = e THEN 'out' ELSE 'in' END
                    }) AS neighbors,
                    collect(DISTINCT c.chunk_id) AS chunks
            """, eid=entity_id)

            record = result.single()
            if record:
                e = record['e']
                if e['entity_id'] not in seen_entities:
                    entities.append({
                        'id': e['entity_id'],
                        'name': e['canonical_name'],
                        'type': e['type'],
                        'is_seed': True
                    })
                    seen_entities.add(e['entity_id'])

                for item in record['neighbors']:
                    n = item['neighbor']
                    if n and n['entity_id'] not in seen_entities:
                        entities.append({
                            'id': n['entity_id'],
                            'name': n['canonical_name'],
                            'type': n['type'],
                            'is_seed': False
                        })
                        seen_entities.add(n['entity_id'])

                        relations.append({
                            'type': item['rel_type'],
                            'direction': item['direction'],
                            'from_seed': e['canonical_name'],
                            'to': n['canonical_name']
                        })

                chunk_ids.update(record['chunks'])

        chunks = self._get_chunks(session, list(chunk_ids)[:15])

        return TraversalResult(
            entities=entities,
            relations=relations,
            chunks=chunks,
            query_type="C",
            traversal_method="1-hop expansion"
        )

    # =========================================================================
    # Type D: Causal - Follow causal relations
    # =========================================================================
    def traverse_causal(self, session, seeds: List[Dict]) -> TraversalResult:
        """Follow CAUSES/LEADS_TO/INFLUENCES relations"""
        entities = []
        relations = []
        chunk_ids = set()
        seen_entities = set()

        for seed in seeds[:2]:
            entity_id = seed.get('id')
            if not entity_id:
                continue

            # Follow causal relations (relations with causal type property)
            result = session.run("""
                MATCH (e:Entity {entity_id: $eid})
                OPTIONAL MATCH (e)-[r:RELATION]-(other:Entity)
                WHERE r.type IN ['CAUSES', 'LEADS_TO', 'INFLUENCES', 'RESULTS_IN']
                OPTIONAL MATCH (e)<-[:REFERS_TO]-(m:Mention)<-[:HAS_MENTION]-(c:Chunk)
                RETURN e,
                    collect(DISTINCT other) AS causal_nodes,
                    collect(DISTINCT r) AS causal_rels,
                    collect(DISTINCT c.chunk_id) AS direct_chunks
            """, eid=entity_id)

            record = result.single()
            if record:
                e = record['e']
                if e['entity_id'] not in seen_entities:
                    entities.append({
                        'id': e['entity_id'],
                        'name': e['canonical_name'],
                        'type': e['type'],
                        'is_seed': True
                    })
                    seen_entities.add(e['entity_id'])

                for n in record['causal_nodes']:
                    if n and hasattr(n, '__getitem__') and 'entity_id' in n:
                        if n['entity_id'] not in seen_entities:
                            entities.append({
                                'id': n['entity_id'],
                                'name': n['canonical_name'],
                                'type': n['type'],
                                'is_seed': False
                            })
                            seen_entities.add(n['entity_id'])

                for r in record['causal_rels']:
                    if r:
                        relations.append({
                            'type': r['type'],
                            'is_causal': r['type'] in CAUSAL_RELATIONS
                        })

                chunk_ids.update(record['direct_chunks'])

        # If no causal relations found, fallback to listing
        if len(entities) <= len(seeds):
            return self.traverse_listing(session, seeds)

        chunks = self._get_chunks(session, list(chunk_ids)[:15])

        return TraversalResult(
            entities=entities,
            relations=relations,
            chunks=chunks,
            query_type="D",
            traversal_method="causal traversal"
        )

    # =========================================================================
    # Type E: Overview - BFS 2-hop from seeds
    # =========================================================================
    def traverse_overview(self, session, seeds: List[Dict]) -> TraversalResult:
        """BFS 2-hop tu seeds"""
        entities = []
        relations = []
        chunk_ids = set()
        seen_entities = set()

        for seed in seeds[:3]:  # Max 3 seeds for overview
            entity_id = seed.get('id')
            if not entity_id:
                continue

            # 2-hop BFS
            result = session.run("""
                MATCH (e:Entity {entity_id: $eid})
                OPTIONAL MATCH path = (e)-[:RELATION*1..2]-(neighbor:Entity)
                OPTIONAL MATCH (e)<-[:REFERS_TO]-(m:Mention)<-[:HAS_MENTION]-(c:Chunk)
                WITH e, path, collect(DISTINCT c.chunk_id) AS direct_chunks
                UNWIND CASE WHEN path IS NULL THEN [null] ELSE nodes(path) END AS n
                UNWIND CASE WHEN path IS NULL THEN [null] ELSE relationships(path) END AS rel
                RETURN e,
                    collect(DISTINCT n) AS all_nodes,
                    collect(DISTINCT rel) AS all_rels,
                    direct_chunks
                LIMIT 1
            """, eid=entity_id)

            record = result.single()
            if record:
                e = record['e']
                if e['entity_id'] not in seen_entities:
                    entities.append({
                        'id': e['entity_id'],
                        'name': e['canonical_name'],
                        'type': e['type'],
                        'is_seed': True,
                        'hop': 0
                    })
                    seen_entities.add(e['entity_id'])

                for n in record['all_nodes'][:20]:  # Limit neighbors
                    if n and hasattr(n, '__getitem__') and 'entity_id' in n:
                        if n['entity_id'] not in seen_entities:
                            entities.append({
                                'id': n['entity_id'],
                                'name': n['canonical_name'],
                                'type': n['type'],
                                'is_seed': False
                            })
                            seen_entities.add(n['entity_id'])

                for r in record['all_rels'][:30]:  # Limit relations
                    if r:
                        relations.append({'type': r.type})

                chunk_ids.update(record['direct_chunks'])

        chunks = self._get_chunks(session, list(chunk_ids)[:20])

        return TraversalResult(
            entities=entities,
            relations=relations,
            chunks=chunks,
            query_type="E",
            traversal_method="BFS 2-hop"
        )

    # =========================================================================
    # Helper: Get chunks by IDs
    # =========================================================================
    def _get_chunks(self, session, chunk_ids: List[str]) -> List[Dict]:
        """Lay noi dung chunks theo IDs"""
        if not chunk_ids:
            return []

        result = session.run("""
            MATCH (c:Chunk)
            WHERE c.chunk_id IN $ids
            RETURN c.chunk_id AS id, c.text AS text
            ORDER BY c.chunk_id
        """, ids=chunk_ids)

        return [dict(r) for r in result]

    # =========================================================================
    # Main traverse method
    # =========================================================================
    def traverse(self, query_type: str, seeds: List[Dict],
                 verbose: bool = False) -> TraversalResult:
        """
        Duyet do thi theo loai cau hoi

        Args:
            query_type: A, B, C, D, E, or F
            seeds: List of seed entities from entity linking
            verbose: Print debug info

        Returns:
            TraversalResult
        """
        if verbose:
            print(f"\n[Graph Traversal] Type: {query_type}, Seeds: {len(seeds)}")

        with self.driver.session() as session:
            if query_type == "A":
                result = self.traverse_definition(session, seeds)
            elif query_type == "B":
                result = self.traverse_two_entity(session, seeds)
            elif query_type == "C":
                result = self.traverse_listing(session, seeds)
            elif query_type == "D":
                result = self.traverse_causal(session, seeds)
            elif query_type == "E":
                result = self.traverse_overview(session, seeds)
            else:  # F or unknown
                result = TraversalResult(
                    entities=[],
                    relations=[],
                    chunks=[],
                    query_type="F",
                    traversal_method="none (out-of-scope)"
                )

        if verbose:
            print(f"  Found: {len(result.entities)} entities, "
                  f"{len(result.relations)} relations, {len(result.chunks)} chunks")
            print(f"  Method: {result.traversal_method}")

        return result


# =============================================================================
# Convenience Function
# =============================================================================

def traverse_graph(query_type: str, seeds: List[Dict],
                   verbose: bool = False) -> TraversalResult:
    """
    Convenience function de duyet do thi

    Usage:
        result = traverse_graph("A", seeds)
    """
    traverser = GraphTraverser()
    try:
        return traverser.traverse(query_type, seeds, verbose=verbose)
    finally:
        traverser.close()


# =============================================================================
# Test
# =============================================================================

def test_traversal():
    """Test graph traversal"""
    from entity_linker import link_entities
    from query_classifier import classify_query

    test_questions = [
        "Tư tưởng Hồ Chí Minh là gì?",
        "Mối quan hệ giữa độc lập dân tộc và chủ nghĩa xã hội?",
        "Những đặc điểm của tư tưởng Hồ Chí Minh?",
        "Tại sao Hồ Chí Minh ra đi tìm đường cứu nước?",
        "Trình bày về Đảng Cộng sản Việt Nam?",
    ]

    print("=" * 70)
    print("T5.3: TEST GRAPH TRAVERSAL")
    print("=" * 70)

    traverser = GraphTraverser()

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
            result = traverser.traverse(qclass.type, seeds)

            print(f"Method: {result.traversal_method}")
            print(f"Entities: {len(result.entities)}")
            for e in result.entities[:5]:
                seed_mark = "*" if e.get('is_seed') else " "
                print(f"  {seed_mark} {e['name']} ({e['type']})")
            if len(result.entities) > 5:
                print(f"  ... and {len(result.entities) - 5} more")

            print(f"Relations: {len(result.relations)}")
            print(f"Chunks: {len(result.chunks)}")
            if result.chunks:
                print(f"  First chunk preview: {result.chunks[0]['text'][:100]}...")

    finally:
        traverser.close()

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_traversal()
