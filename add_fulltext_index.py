"""
T4.3: Them fulltext index cho entity linking
"""

import os
import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from neo4j import GraphDatabase

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")


def add_fulltext_indexes():
    print("=" * 60)
    print("T4.3: Add Fulltext Index for Entity Linking")
    print("=" * 60)

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        with driver.session() as session:
            # 1. Fulltext index on Entity names
            print("\n[1/3] Creating fulltext index on Entity names...")
            try:
                session.run("""
                    CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS
                    FOR (e:Entity)
                    ON EACH [e.canonical_name, e.name_folded]
                """)
                print("  OK: entity_fulltext created")
            except Exception as e:
                if "already exists" in str(e).lower():
                    print("  SKIP: entity_fulltext already exists")
                else:
                    print(f"  ERROR: {e}")

            # 2. Fulltext index on Entity aliases
            print("\n[2/3] Creating fulltext index on Entity aliases...")
            try:
                # Neo4j fulltext can index string arrays
                session.run("""
                    CREATE FULLTEXT INDEX entity_aliases_fulltext IF NOT EXISTS
                    FOR (e:Entity)
                    ON EACH [e.aliases]
                    OPTIONS {
                        indexConfig: {
                            `fulltext.analyzer`: 'standard-no-stop-words'
                        }
                    }
                """)
                print("  OK: entity_aliases_fulltext created")
            except Exception as e:
                if "already exists" in str(e).lower():
                    print("  SKIP: entity_aliases_fulltext already exists")
                else:
                    print(f"  WARN: {e}")

            # 3. Additional indexes for faster lookup
            print("\n[3/3] Creating additional indexes...")
            indexes = [
                ("CREATE INDEX entity_canonical IF NOT EXISTS FOR (e:Entity) ON (e.canonical_name)", "entity_canonical"),
                ("CREATE INDEX chunk_id_idx IF NOT EXISTS FOR (c:Chunk) ON (c.chunk_id)", "chunk_id_idx"),
                ("CREATE INDEX relation_type IF NOT EXISTS FOR ()-[r:RELATION]-() ON (r.type)", "relation_type"),
            ]

            for query, name in indexes:
                try:
                    session.run(query)
                    print(f"  OK: {name} created")
                except Exception as e:
                    if "already exists" in str(e).lower():
                        print(f"  SKIP: {name} already exists")
                    else:
                        print(f"  WARN: {e}")

            # Verify indexes
            print("\n" + "=" * 60)
            print("VERIFICATION")
            print("=" * 60)

            result = session.run("SHOW INDEXES")
            indexes = list(result)

            print(f"\nTotal indexes: {len(indexes)}")
            print("\nIndex list:")
            for idx in indexes:
                idx_dict = dict(idx)
                name = idx_dict.get('name', 'N/A')
                state = idx_dict.get('state', 'N/A')
                idx_type = idx_dict.get('type', 'N/A')
                print(f"  - {name}: {idx_type} ({state})")

            # Test fulltext search
            print("\n" + "=" * 60)
            print("TEST FULLTEXT SEARCH")
            print("=" * 60)

            test_queries = ["Hồ Chí Minh", "Đảng", "cách mạng"]

            for search_term in test_queries:
                print(f"\nSearching: '{search_term}'")
                try:
                    result = session.run("""
                        CALL db.index.fulltext.queryNodes('entity_fulltext', $term)
                        YIELD node, score
                        RETURN node.canonical_name AS name, node.type AS type, score
                        LIMIT 5
                    """, term=search_term)

                    records = list(result)
                    if records:
                        for r in records:
                            print(f"  - {r['name']} ({r['type']}) - score: {r['score']:.2f}")
                    else:
                        print("  No results")
                except Exception as e:
                    print(f"  ERROR: {e}")

            print("\n" + "=" * 60)
            print("DONE!")
            print("=" * 60)

    finally:
        driver.close()


if __name__ == "__main__":
    add_fulltext_indexes()
