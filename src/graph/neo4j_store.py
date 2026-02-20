from neo4j import GraphDatabase
import os

class Neo4jMultimodalStore:
    """Manages Graph operations for Entity Linking."""
    def __init__(self, uri: str = None, user: str = None, password: str = None):
        self.uri = uri or os.getenv("NEO4J_URI")
        self.user = user or os.getenv("NEO4J_USER")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        self.driver.close()

    def link_visual_entity(self, clip_embedding: list):
        """Finds closest entity in graph using vector similarity on vision embeddings."""
        with self.driver.session() as session:
            # Example Cypher for Vector Search in Neo4j 5.x
            query = """
            CALL db.index.vector.queryNodes('entity_vision_index', 5, $embedding)
            YIELD node, score
            RETURN node.name as name, node.description as description, score
            """
            result = session.run(query, embedding=clip_embedding)
            return [record.data() for record in result]

    def get_context_subgraph(self, entity_name: str):
        """Retrieves 2-hop neighborhood for relational context."""
        with self.driver.session() as session:
            query = """
            MATCH (e:Entity {name: $name})-[r*1..2]-(neighbor)
            RETURN e, r, neighbor
            """
            result = session.run(query, name=entity_name)
            return result.data()
