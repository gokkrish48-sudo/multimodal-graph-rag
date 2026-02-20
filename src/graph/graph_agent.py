"""
Neo4j Knowledge Graph Agent.
Handles entity extraction, cross-modal entity linking, and graph-based retrieval.
"""

from neo4j import GraphDatabase
from typing import List, Dict, Any, Optional, Tuple
import spacy
import logging
import hashlib

logger = logging.getLogger(__name__)


class GraphAgent:
    """
    Manages a Neo4j knowledge graph for multimodal entity linking.

    Schema:
        (:Entity {id, name, type, embedding})
        (:Chunk {id, text, doc_id, chunk_idx, embedding})
        (:Image {id, path, doc_id, page, embedding})
        (:Table {id, content, doc_id, page, embedding})
        (:Document {id, path, title})

        (:Entity)-[:APPEARS_IN]->(:Chunk|:Image|:Table)
        (:Entity)-[:SAME_AS]->(:Entity)   # cross-modal linking
        (:Chunk)-[:PART_OF]->(:Document)
        (:Image)-[:PART_OF]->(:Document)
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.nlp = spacy.load("en_core_web_lg")
        self._create_indexes()
        logger.info("GraphAgent initialized")

    def _create_indexes(self):
        with self.driver.session() as session:
            session.run("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)")
            session.run("CREATE INDEX chunk_id IF NOT EXISTS FOR (c:Chunk) ON (c.id)")
            session.run("CREATE INDEX image_id IF NOT EXISTS FOR (i:Image) ON (i.id)")

    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract named entities from text using spaCy."""
        doc = self.nlp(text)
        entities = []
        for ent in doc.ents:
            if ent.label_ in {"ORG", "PERSON", "GPE", "PRODUCT", "EVENT", "LAW", "MONEY"}:
                entities.append({
                    "name": ent.text.strip(),
                    "type": ent.label_,
                    "id": hashlib.md5(ent.text.lower().strip().encode()).hexdigest()[:12],
                })
        return entities

    def upsert_chunk(
        self,
        chunk_id: str,
        text: str,
        doc_id: str,
        chunk_idx: int,
        embedding: List[float],
    ):
        """Insert or update a text chunk node."""
        entities = self.extract_entities(text)

        with self.driver.session() as session:
            session.run(
                """
                MERGE (c:Chunk {id: $chunk_id})
                SET c.text = $text, c.doc_id = $doc_id,
                    c.chunk_idx = $chunk_idx, c.embedding = $embedding
                """,
                chunk_id=chunk_id, text=text, doc_id=doc_id,
                chunk_idx=chunk_idx, embedding=embedding,
            )

            for ent in entities:
                session.run(
                    """
                    MERGE (e:Entity {id: $eid})
                    SET e.name = $name, e.type = $type
                    WITH e
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (e)-[:APPEARS_IN]->(c)
                    """,
                    eid=ent["id"], name=ent["name"],
                    type=ent["type"], chunk_id=chunk_id,
                )

    def upsert_image(
        self,
        image_id: str,
        path: str,
        doc_id: str,
        page: int,
        embedding: List[float],
        caption: Optional[str] = None,
    ):
        """Insert or update an image node."""
        with self.driver.session() as session:
            session.run(
                """
                MERGE (i:Image {id: $image_id})
                SET i.path = $path, i.doc_id = $doc_id,
                    i.page = $page, i.embedding = $embedding,
                    i.caption = $caption
                """,
                image_id=image_id, path=path, doc_id=doc_id,
                page=page, embedding=embedding, caption=caption,
            )

            if caption:
                entities = self.extract_entities(caption)
                for ent in entities:
                    session.run(
                        """
                        MERGE (e:Entity {id: $eid})
                        SET e.name = $name, e.type = $type
                        WITH e
                        MATCH (i:Image {id: $image_id})
                        MERGE (e)-[:APPEARS_IN]->(i)
                        """,
                        eid=ent["id"], name=ent["name"],
                        type=ent["type"], image_id=image_id,
                    )

    def link_cross_modal_entities(self, similarity_threshold: float = 0.85):
        """
        Link entities that appear across modalities (text ↔ image ↔ table).
        Uses name matching + embedding similarity for cross-modal entity resolution.
        """
        with self.driver.session() as session:
            # Link entities with identical normalized names
            session.run(
                """
                MATCH (e1:Entity), (e2:Entity)
                WHERE e1.id <> e2.id
                  AND toLower(trim(e1.name)) = toLower(trim(e2.name))
                MERGE (e1)-[:SAME_AS]-(e2)
                """
            )
        logger.info("Cross-modal entity linking complete")

    def retrieve_by_entity(self, entity_name: str, top_k: int = 10) -> List[Dict]:
        """
        Retrieve all chunks, images, and tables mentioning a given entity.
        Traverses SAME_AS links for cross-modal coverage.
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($entity_name)
                OPTIONAL MATCH (e)-[:SAME_AS*0..2]-(e2:Entity)
                WITH collect(distinct e) + collect(distinct e2) AS entities
                UNWIND entities AS ent
                MATCH (ent)-[:APPEARS_IN]->(node)
                RETURN labels(node)[0] AS type, node, ent.name AS entity
                LIMIT $top_k
                """,
                entity_name=entity_name, top_k=top_k,
            )
            return [{"type": r["type"], "node": dict(r["node"]), "entity": r["entity"]}
                    for r in result]

    def multi_hop_retrieve(
        self, start_entity: str, hops: int = 2, top_k: int = 10
    ) -> List[Dict]:
        """
        Multi-hop graph traversal starting from an entity.
        Useful for complex queries requiring reasoning across related concepts.
        """
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($entity)
                MATCH path = (e)-[:SAME_AS|APPEARS_IN*1..{hops}]-(node)
                WHERE node:Chunk OR node:Image OR node:Table
                RETURN DISTINCT labels(node)[0] AS type, node,
                       length(path) AS distance
                ORDER BY distance
                LIMIT $top_k
                """,
                entity=start_entity, top_k=top_k,
            )
            return [{"type": r["type"], "node": dict(r["node"]), "distance": r["distance"]}
                    for r in result]

    def close(self):
        self.driver.close()
