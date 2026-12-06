"""Knowledge graph of papers, authors and research entities, stored in Kuzu (embedded, Cypher).

Schema
    (:Author)-[:AUTHORED]->(:Paper)
    (:Paper)-[:PROPOSES]->(:Entity {type: "method"})
    (:Paper)-[:MENTIONS]->(:Entity {type: task | dataset | metric | method})

Kuzu runs in-process, so there is no database server to set up. Note: the upstream
Kuzu project was archived in October 2025; LadybugDB is a maintained fork with the
same Cypher API if you need ongoing fixes.
"""

from __future__ import annotations

import re
import shutil
from functools import cached_property

import kuzu

from . import config
from .extract import normalise

SCHEMA = [
    "CREATE NODE TABLE Paper(id STRING, title STRING, abstract STRING, published STRING, url STRING, "
    "summary STRING, proposed_method STRING, PRIMARY KEY(id))",
    "CREATE NODE TABLE Author(name STRING, PRIMARY KEY(name))",
    "CREATE NODE TABLE Entity(key STRING, name STRING, type STRING, PRIMARY KEY(key))",
    "CREATE REL TABLE AUTHORED(FROM Author TO Paper)",
    "CREATE REL TABLE PROPOSES(FROM Paper TO Entity)",
    "CREATE REL TABLE MENTIONS(FROM Paper TO Entity)",
]


def build(papers: list[dict], extractions: list[dict]) -> None:
    if config.GRAPH_DIR.exists():
        shutil.rmtree(config.GRAPH_DIR) if config.GRAPH_DIR.is_dir() else config.GRAPH_DIR.unlink()
    db = kuzu.Database(str(config.GRAPH_DIR))
    conn = kuzu.Connection(db)
    for stmt in SCHEMA:
        conn.execute(stmt)
    ext = {e["paper_id"]: e for e in extractions}
    for p in papers:
        e = ext.get(p["id"], {})
        conn.execute(
            "CREATE (:Paper {id: $id, title: $title, abstract: $abstract, published: $published, url: $url, "
            "summary: $summary, proposed_method: $pm})",
            {
                "id": p["id"],
                "title": p["title"],
                "abstract": p["abstract"],
                "published": p["published"],
                "url": p["url"],
                "summary": e.get("summary", ""),
                "pm": e.get("proposed_method", ""),
            },
        )
        for name in p["authors"]:
            conn.execute("MERGE (:Author {name: $n})", {"n": name})
            conn.execute(
                "MATCH (a:Author {name: $n}), (p:Paper {id: $id}) CREATE (a)-[:AUTHORED]->(p)", {"n": name, "id": p["id"]}
            )
        if e.get("proposed_method"):
            key = f"method:{normalise(e['proposed_method'])}"
            conn.execute("MERGE (x:Entity {key: $k}) ON CREATE SET x.name = $name, x.type = 'method'", {"k": key, "name": e["proposed_method"]})
            conn.execute("MATCH (p:Paper {id: $id}), (x:Entity {key: $k}) CREATE (p)-[:PROPOSES]->(x)", {"id": p["id"], "k": key})
        for ent in e.get("entities", []):
            key = f"{ent['type']}:{ent['key']}"
            conn.execute(
                "MERGE (x:Entity {key: $k}) ON CREATE SET x.name = $name, x.type = $t",
                {"k": key, "name": ent["name"], "t": ent["type"]},
            )
            conn.execute("MATCH (p:Paper {id: $id}), (x:Entity {key: $k}) MERGE (p)-[:MENTIONS]->(x)", {"id": p["id"], "k": key})


def _canon(text: str) -> str:
    """Word-by-word canonical form used for linking question text to entity names."""
    words = re.sub(r"[^\w\s.+/]", " ", text.lower().replace("-", " ")).split()
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words)


class Graph:
    def __init__(self, path=config.GRAPH_DIR):
        self.db = kuzu.Database(str(path), read_only=True)
        self.conn = kuzu.Connection(self.db)

    def rows(self, query: str, params: dict | None = None) -> list[list]:
        res = self.conn.execute(query, params or {})
        out = []
        while res.has_next():
            out.append(res.get_next())
        return out

    @cached_property
    def _entity_index(self) -> dict[str, list[str]]:
        """normalised name -> entity keys (one name can be e.g. both a method and a dataset)."""
        idx: dict[str, list[str]] = {}
        for key, name in self.rows("MATCH (e:Entity) RETURN e.key, e.name"):
            # "multimodal large language models (MLLMs)" is linked by its full name and its acronym
            aliases = {_canon(re.sub(r"\([^)]*\)", " ", name))} | {_canon(a) for a in re.findall(r"\(([^)]+)\)", name)}
            for alias in aliases - {""}:
                if key not in idx.setdefault(alias, []):
                    idx[alias].append(key)
        return idx

    @cached_property
    def _authors(self) -> list[str]:
        return [r[0] for r in self.rows("MATCH (a:Author) RETURN a.name")]

    def link_entities(self, question: str) -> list[str]:
        """Entity keys whose name appears in the question as whole words (longest names first)."""
        q = " " + _canon(question) + " "
        hits, taken = [], []
        for name in sorted(self._entity_index, key=len, reverse=True):
            if len(name) < 3:
                continue
            pos = q.find(f" {name} ")
            if pos >= 0 and not any(s <= pos < e for s, e in taken):
                taken.append((pos, pos + len(name) + 1))
                hits.extend(self._entity_index[name])
        return hits

    def link_authors(self, question: str) -> list[str]:
        ql = question.lower()
        return [a for a in self._authors if len(a) > 5 and a.lower() in ql]

    def papers_for_entities(self, keys: list[str], limit: int = 10) -> list[tuple[str, int]]:
        if not keys:
            return []
        return [
            (r[0], r[1])
            for r in self.rows(
                "MATCH (p:Paper)-[]->(e:Entity) WHERE e.key IN $keys "
                "RETURN p.id, count(DISTINCT e) AS n ORDER BY n DESC LIMIT $k",
                {"keys": keys, "k": limit},
            )
        ]

    def papers_for_authors(self, names: list[str]) -> list[str]:
        if not names:
            return []
        return [r[0] for r in self.rows("MATCH (a:Author)-[:AUTHORED]->(p:Paper) WHERE a.name IN $n RETURN DISTINCT p.id", {"n": names})]

    def related_papers(self, paper_ids: list[str], limit: int = 5) -> list[tuple[str, int, list[str]]]:
        """Papers sharing the most non-trivial entities with the given papers."""
        if not paper_ids:
            return []
        return [
            (r[0], r[1], r[2])
            for r in self.rows(
                "MATCH (p:Paper)-[:MENTIONS|:PROPOSES]->(e:Entity)<-[:MENTIONS|:PROPOSES]-(q:Paper) "
                "WHERE p.id IN $ids AND NOT q.id IN $ids AND e.type <> 'metric' "
                "RETURN q.id, count(DISTINCT e) AS shared, collect(DISTINCT e.name) "
                "ORDER BY shared DESC LIMIT $k",
                {"ids": paper_ids, "k": limit},
            )
        ]

    def paper_card(self, paper_id: str) -> dict:
        title, url, summary, proposed, published = self.rows(
            "MATCH (p:Paper {id: $id}) RETURN p.title, p.url, p.summary, p.proposed_method, p.published", {"id": paper_id}
        )[0]
        authors = [r[0] for r in self.rows("MATCH (a:Author)-[:AUTHORED]->(p:Paper {id: $id}) RETURN a.name", {"id": paper_id})]
        ents: dict[str, list[str]] = {}
        for name, etype in self.rows("MATCH (p:Paper {id: $id})-[:MENTIONS]->(e:Entity) RETURN e.name, e.type", {"id": paper_id}):
            ents.setdefault(etype, []).append(name)
        return {
            "id": paper_id,
            "title": title,
            "url": url,
            "published": published,
            "summary": summary,
            "proposed_method": proposed,
            "authors": authors,
            "entities": ents,
        }

    def stats(self) -> dict:
        count = lambda q: self.rows(q)[0][0]  # noqa: E731
        return {
            "papers": count("MATCH (p:Paper) RETURN count(p)"),
            "authors": count("MATCH (a:Author) RETURN count(a)"),
            "entities": count("MATCH (e:Entity) RETURN count(e)"),
            "edges": count("MATCH ()-[r]->() RETURN count(r)"),
        }

    def top_entities(self, etype: str, limit: int = 10) -> list[tuple[str, int]]:
        return [
            (r[0], r[1])
            for r in self.rows(
                "MATCH (p:Paper)-[:MENTIONS]->(e:Entity {type: $t}) RETURN e.name, count(p) AS n ORDER BY n DESC LIMIT $k",
                {"t": etype, "k": limit},
            )
        ]
