"""
Neo4j Loader: Load du lieu tu JSONL vao Neo4j

Yeu cau:
1. Cai dat Neo4j Community Edition
2. Cai dat: pip install neo4j

Chay: python neo4j_loader.py
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

try:
    from neo4j import GraphDatabase
except ImportError:
    print("ERROR: neo4j package not installed")
    print("Run: pip install neo4j")
    sys.exit(1)


class Neo4jLoader:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.run_id = "run_001"

    def close(self):
        self.driver.close()

    def verify_connection(self) -> bool:
        """Kiem tra ket noi"""
        try:
            with self.driver.session() as session:
                result = session.run("RETURN 1 AS test")
                return result.single()["test"] == 1
        except Exception as e:
            print(f"Connection error: {e}")
            return False

    def clear_database(self):
        """Xoa toan bo du lieu (can than!)"""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("  Database cleared")

    def create_constraints(self):
        """Tao constraints va indexes"""
        constraints = [
            "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT mention_id IF NOT EXISTS FOR (m:Mention) REQUIRE m.mention_id IS UNIQUE",
            "CREATE CONSTRAINT evidence_id IF NOT EXISTS FOR (v:Evidence) REQUIRE v.evidence_id IS UNIQUE",
        ]

        indexes = [
            "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name_folded)",
            "CREATE INDEX evidence_rel IF NOT EXISTS FOR (v:Evidence) ON (v.rel_id)",
        ]

        with self.driver.session() as session:
            for query in constraints + indexes:
                try:
                    session.run(query)
                except Exception as e:
                    # Constraint may already exist
                    pass

        print("  Constraints and indexes created")

    def load_chunks(self, chunks_path: Path):
        """Load chunks vao Neo4j"""
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

        with self.driver.session() as session:
            for chunk in chunks:
                session.run("""
                    MERGE (c:Chunk {chunk_id: $chunk_id})
                    SET c.text = $text,
                        c.position = $position,
                        c.pages = $pages,
                        c.run_id = $run_id
                """, chunk_id=chunk["chunk_id"],
                     text=chunk.get("text", ""),
                     position=chunk.get("position", 0),
                     pages=chunk.get("pages", []),
                     run_id=self.run_id)

        print(f"  Loaded {len(chunks)} chunks")

    def load_entities(self, entities_path: Path):
        """Load entities vao Neo4j"""
        entities = []
        with open(entities_path, encoding="utf-8") as f:
            for line in f:
                entities.append(json.loads(line))

        with self.driver.session() as session:
            for ent in entities:
                session.run("""
                    MERGE (e:Entity {entity_id: $entity_id})
                    SET e.canonical_name = $canonical_name,
                        e.type = $type,
                        e.name_folded = $name_folded,
                        e.aliases = $aliases,
                        e.mention_count = $mention_count,
                        e.run_id = $run_id
                """, entity_id=ent["entity_id"],
                     canonical_name=ent["canonical_name"],
                     type=ent["type"],
                     name_folded=ent["name_folded"],
                     aliases=ent.get("aliases", []),
                     mention_count=ent.get("mention_count", 0),
                     run_id=self.run_id)

        print(f"  Loaded {len(entities)} entities")

    def load_relations(self, relations_path: Path):
        """Load relations vao Neo4j"""
        relations = []
        with open(relations_path, encoding="utf-8") as f:
            for line in f:
                relations.append(json.loads(line))

        # Group by relation type
        by_type = {}
        for rel in relations:
            rel_type = rel["relation"]
            if rel_type not in by_type:
                by_type[rel_type] = []
            by_type[rel_type].append(rel)

        with self.driver.session() as session:
            for rel_type, rels in by_type.items():
                # Create edges for each type
                for rel in rels:
                    # Use APOC or direct Cypher
                    # Note: Neo4j doesn't allow dynamic relationship types in standard Cypher
                    # We'll use a workaround with properties
                    session.run("""
                        MATCH (h:Entity {entity_id: $head_id})
                        MATCH (t:Entity {entity_id: $tail_id})
                        MERGE (h)-[r:RELATION {rel_id: $rel_id}]->(t)
                        SET r.type = $rel_type,
                            r.relation_original = $relation_original,
                            r.support_count = $support_count,
                            r.run_id = $run_id
                    """, head_id=rel["head_id"],
                         tail_id=rel["tail_id"],
                         rel_id=rel["rel_id"],
                         rel_type=rel["relation"],
                         relation_original=rel.get("relation_original", ""),
                         support_count=rel.get("support_count", 1),
                         run_id=self.run_id)

        print(f"  Loaded {len(relations)} relations")

    def load_evidences(self, evidences_path: Path):
        """Load evidences vao Neo4j"""
        evidences = []
        with open(evidences_path, encoding="utf-8") as f:
            for line in f:
                evidences.append(json.loads(line))

        # Deduplicate by evidence_id
        seen = set()
        unique_evidences = []
        for ev in evidences:
            if ev["evidence_id"] not in seen:
                seen.add(ev["evidence_id"])
                unique_evidences.append(ev)

        with self.driver.session() as session:
            for ev in unique_evidences:
                session.run("""
                    MERGE (v:Evidence {evidence_id: $evidence_id})
                    SET v.rel_id = $rel_id,
                        v.chunk_id = $chunk_id,
                        v.quote = $quote,
                        v.char_start = $char_start,
                        v.char_end = $char_end,
                        v.page = $page,
                        v.page_end = $page_end,
                        v.run_id = $run_id
                """, evidence_id=ev["evidence_id"],
                     rel_id=ev["rel_id"],
                     chunk_id=ev["chunk_id"],
                     quote=ev.get("quote", ""),
                     char_start=ev.get("char_start", -1),
                     char_end=ev.get("char_end", -1),
                     page=ev.get("page"),
                     page_end=ev.get("page_end"),
                     run_id=self.run_id)

                # Link evidence to chunk
                session.run("""
                    MATCH (v:Evidence {evidence_id: $evidence_id})
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    MERGE (v)-[:IN_CHUNK]->(c)
                """, evidence_id=ev["evidence_id"], chunk_id=ev["chunk_id"])

        print(f"  Loaded {len(unique_evidences)} evidences")

    def load_mentions(self, mentions_path: Path):
        """Load mentions vao Neo4j"""
        mentions = []
        with open(mentions_path, encoding="utf-8") as f:
            for line in f:
                mentions.append(json.loads(line))

        with self.driver.session() as session:
            for m in mentions:
                session.run("""
                    MERGE (m:Mention {mention_id: $mention_id})
                    SET m.surface = $surface,
                        m.char_start = $char_start,
                        m.char_end = $char_end,
                        m.source = $source,
                        m.run_id = $run_id
                """, mention_id=m["mention_id"],
                     surface=m.get("surface", ""),
                     char_start=m.get("char_start", -1),
                     char_end=m.get("char_end", -1),
                     source=m.get("source", "llm"),
                     run_id=self.run_id)

                # Link to chunk
                session.run("""
                    MATCH (m:Mention {mention_id: $mention_id})
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    MERGE (c)-[:HAS_MENTION]->(m)
                """, mention_id=m["mention_id"], chunk_id=m["chunk_id"])

                # Link to entity
                session.run("""
                    MATCH (m:Mention {mention_id: $mention_id})
                    MATCH (e:Entity {entity_id: $entity_id})
                    MERGE (m)-[:REFERS_TO]->(e)
                """, mention_id=m["mention_id"], entity_id=m["entity_id"])

        print(f"  Loaded {len(mentions)} mentions")

    def run_validation(self):
        """Chay cac kiem tra sau khi nap"""
        checks = []

        with self.driver.session() as session:
            # K1: Evidence khong co chunk
            result = session.run("""
                MATCH (v:Evidence)
                WHERE NOT (v)-[:IN_CHUNK]->(:Chunk)
                RETURN count(v) AS count
            """)
            k1 = result.single()["count"]
            checks.append(("K1: Evidence missing chunk", k1))

            # K3: Relation khong co evidence
            result = session.run("""
                MATCH (:Entity)-[r:RELATION]->(:Entity)
                WHERE NOT EXISTS {
                    MATCH (v:Evidence {rel_id: r.rel_id})
                }
                RETURN count(r) AS count
            """)
            k3 = result.single()["count"]
            checks.append(("K3: Relation missing evidence", k3))

            # K4: Mention khong co entity
            result = session.run("""
                MATCH (m:Mention)
                WHERE NOT (m)-[:REFERS_TO]->(:Entity)
                RETURN count(m) AS count
            """)
            k4 = result.single()["count"]
            checks.append(("K4: Mention missing entity", k4))

            # Count nodes
            result = session.run("MATCH (e:Entity) RETURN count(e) AS count")
            entity_count = result.single()["count"]

            result = session.run("MATCH (:Entity)-[r:RELATION]->(:Entity) RETURN count(r) AS count")
            relation_count = result.single()["count"]

            result = session.run("MATCH (c:Chunk) RETURN count(c) AS count")
            chunk_count = result.single()["count"]

        print("\n  Validation Results:")
        all_pass = True
        for name, count in checks:
            status = "PASS" if count == 0 else "FAIL"
            if count > 0:
                all_pass = False
            print(f"    {name}: {count} ({status})")

        print(f"\n  Summary:")
        print(f"    Entities: {entity_count}")
        print(f"    Relations: {relation_count}")
        print(f"    Chunks: {chunk_count}")

        return all_pass


def main():
    print("=" * 60)
    print("NEO4J LOADER")
    print("=" * 60)

    # Configuration is read from environment variables; do not commit credentials.
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7688")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

    import_dir = Path("workspace/neo4j_import")
    chunks_path = Path("workspace/graph_bfs/chunks.json")

    # Check files exist
    required_files = [
        import_dir / "entities.jsonl",
        import_dir / "relations.jsonl",
        import_dir / "evidences.jsonl",
        import_dir / "mentions.jsonl",
    ]

    print("\n[1/7] Checking input files...")
    for f in required_files:
        if not f.exists():
            print(f"  ERROR: {f} not found!")
            print("  Run convert_to_neo4j.py first")
            return
        print(f"  OK: {f.name}")

    # Connect to Neo4j
    print("\n[2/7] Connecting to Neo4j...")
    print(f"  URI: {NEO4J_URI}")

    try:
        loader = Neo4jLoader(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        if not loader.verify_connection():
            print("  ERROR: Cannot connect to Neo4j")
            print("  Make sure Neo4j is running and credentials are correct")
            return
        print("  Connected!")
    except Exception as e:
        print(f"  ERROR: {e}")
        print("\n  Troubleshooting:")
        print("  1. Make sure Neo4j is running")
        print("  2. Check URI (default: bolt://localhost:7687)")
        print("  3. Check username/password")
        return

    # Clear database (optional)
    print("\n[3/7] Preparing database...")
    # loader.clear_database()  # Uncomment to clear first
    loader.create_constraints()

    # Load data
    print("\n[4/7] Loading chunks...")
    if chunks_path.exists():
        loader.load_chunks(chunks_path)
    else:
        print("  WARNING: chunks.json not found, skipping")

    print("\n[5/7] Loading entities...")
    loader.load_entities(import_dir / "entities.jsonl")

    print("\n[6/7] Loading relations and evidences...")
    loader.load_relations(import_dir / "relations.jsonl")
    loader.load_evidences(import_dir / "evidences.jsonl")

    print("\n[7/7] Loading mentions...")
    loader.load_mentions(import_dir / "mentions.jsonl")

    # Validation
    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)
    all_pass = loader.run_validation()

    loader.close()

    # Summary
    print("\n" + "=" * 60)
    if all_pass:
        print("LOAD COMPLETE - ALL CHECKS PASSED")
    else:
        print("LOAD COMPLETE - SOME CHECKS FAILED")
    print("=" * 60)
    print("\nYou can now query the graph in Neo4j Browser:")
    print("  http://localhost:7474")
    print("\nSample queries:")
    print('  MATCH (e:Entity) RETURN e LIMIT 25')
    print('  MATCH (e:Entity {canonical_name: "Ho Chi Minh"})-[r]->(t) RETURN e, r, t')
    print('  MATCH p=(:Entity)-[:RELATION*1..2]->(:Entity) RETURN p LIMIT 50')


if __name__ == "__main__":
    main()
