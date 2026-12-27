# Huong dan Setup Neo4j cho GraphRAG

## Buoc 1: Cai dat Neo4j

### Option A: Neo4j Desktop (De nhat)
1. Download tu: https://neo4j.com/download/
2. Cai dat va tao project moi
3. Tao database moi, dat password (vd: `password`)
4. Start database

### Option B: Neo4j Community (Docker)
```bash
docker run -d \
  --name neo4j-graphrag \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5.15-community
```

### Option C: Neo4j Community (Windows installer)
1. Download tu: https://neo4j.com/deployment-center/
2. Chon "Neo4j Community Edition"
3. Cai dat va chay Neo4j Console
4. Truy cap http://localhost:7474, doi mat khau

## Buoc 2: Cai dat Python package
```bash
pip install neo4j
```

## Buoc 3: Cau hinh mat khau
Sua file `neo4j_loader.py`, dong 285-287:
```python
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "your_password_here"  # Thay doi o day
```

## Buoc 4: Chay loader
```bash
# Dau tien, convert du lieu (neu chua)
python convert_to_neo4j.py

# Sau do, load vao Neo4j
python neo4j_loader.py
```

## Buoc 5: Kiem tra trong Neo4j Browser
Truy cap: http://localhost:7474

Chay thu cac query:
```cypher
// Dem so node
MATCH (n) RETURN labels(n) AS type, count(*) AS count

// Xem Ho Chi Minh va cac quan he
MATCH (e:Entity {canonical_name: "Hồ Chí Minh"})-[r]->(t) 
RETURN e, r, t LIMIT 20

// Tim duong di giua 2 thuc the
MATCH (a:Entity {canonical_name: "Hồ Chí Minh"})
MATCH (b:Entity {canonical_name: "Đảng Cộng sản Việt Nam"})
MATCH p = shortestPath((a)-[*..4]-(b))
RETURN p

// Xem evidence cua mot quan he
MATCH (e:Evidence {rel_id: "rel_xxx"})
RETURN e.quote, e.page
```

## Files duoc tao ra
```
workspace/neo4j_import/
├── entities.jsonl    # 365 entities
├── relations.jsonl   # 340 relations  
├── evidences.jsonl   # 365 evidences
├── mentions.jsonl    # 803 mentions
└── manifest.json     # Metadata
```

## Troubleshooting

### Loi "Connection refused"
- Kiem tra Neo4j da chay chua
- Kiem tra port 7687 khong bi chiem

### Loi "Authentication failed"
- Kiem tra username/password trong neo4j_loader.py
- Neu dung lan dau, mat khau mac dinh la "neo4j" va can doi

### Loi "Constraint already exists"
- Khong sao, constraint da ton tai tu truoc
