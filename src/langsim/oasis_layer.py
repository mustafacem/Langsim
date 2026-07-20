"""OASIS as the social medium: posts, likes, comments, follows, and feeds.

Language decisions happen outside OASIS so every outgoing utterance is
validated first. OASIS is the authoritative platform: it signs users up,
persists posts/likes/comments/follows, and refreshes its recommendation
table on every `env.step`. What an agent "has seen" is read back from that
table, so the platform's recommender genuinely shapes which conventions
spread.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


class OasisUnavailable(RuntimeError):
    pass


class OasisSocialLayer:
    def __init__(self, run_directory: Path, population_size: int, db_name: str = "oasis.db") -> None:
        self.run_directory = run_directory
        self.population_size = population_size
        self.db_path = run_directory / db_name
        self.env: Any | None = None
        self._action_type: Any | None = None
        self._manual_action: Any | None = None
        self._previous_openai_key: str | None = None

    async def start(self, edges: Iterable[tuple[int, int]]) -> None:
        try:
            import oasis
            from oasis import ActionType, ManualAction, generate_reddit_agent_graph
        except ImportError as error:
            raise OasisUnavailable(
                "camel-oasis is not installed. Run the setup command in README.md."
            ) from error

        self.run_directory.mkdir(parents=True, exist_ok=True)
        profiles_path = self.run_directory / "oasis_profiles.json"
        profiles_path.write_text(json.dumps(_profiles(self.population_size)), encoding="utf-8")
        os.environ["OASIS_DB_PATH"] = str(self.db_path.resolve())
        # OASIS constructs a CAMEL ChatAgent for every social user even when
        # this experiment performs only validated ManualAction calls. CAMEL
        # requires this variable at construction time, despite never sending a
        # request with it. Do not map an OpenRouter credential here: the
        # OpenRouter policies are the only LLM callers.
        self._previous_openai_key = os.environ.get("OPENAI_API_KEY")
        if not self._previous_openai_key:
            os.environ["OPENAI_API_KEY"] = "manual-oasis-actions-only"
        graph = await generate_reddit_agent_graph(
            profile_path=str(profiles_path),
            model=None,
            available_actions=[
                ActionType.CREATE_POST,
                ActionType.LIKE_POST,
                ActionType.CREATE_COMMENT,
                ActionType.FOLLOW,
            ],
        )
        edge_list = list(edges)
        for source, target in edge_list:
            graph.add_edge(source, target)
        self.env = oasis.make(
            agent_graph=graph,
            platform=oasis.DefaultPlatformType.REDDIT,
            database_path=str(self.db_path),
            semaphore=4,
        )
        self._action_type = ActionType
        self._manual_action = ManualAction
        await self.env.reset()
        await self._follow_all(edge_list)

    async def _follow_all(self, edges: list[tuple[int, int]]) -> None:
        """Record the social backbone as real platform follows.

        One agent can carry one action per step, so edges are laid down in
        waves grouped by follower.
        """
        pending = list(edges)
        while pending:
            wave: dict[Any, Any] = {}
            taken: set[int] = set()
            remaining: list[tuple[int, int]] = []
            for source, target in pending:
                if source in taken:
                    remaining.append((source, target))
                    continue
                taken.add(source)
                agent = self.env.agent_graph.get_agent(source)
                wave[agent] = self._manual_action(
                    action_type=self._action_type.FOLLOW,
                    action_args={"followee_id": target},
                )
            await self.env.step(wave)
            pending = remaining

    async def publish_batch(self, posts: dict[int, list[str]]) -> None:
        """Publish every agent's posts for an epoch in a single step.

        OASIS accepts a list of actions per agent and refreshes its
        recommendation table once per step, so a whole epoch costs one refresh
        instead of one per post.
        """
        self._require_started()
        if not posts:
            return
        actions: dict[Any, Any] = {}
        for sender_id, utterances in posts.items():
            agent = self.env.agent_graph.get_agent(sender_id)
            actions[agent] = [
                self._manual_action(
                    action_type=self._action_type.CREATE_POST,
                    action_args={"content": utterance},
                )
                for utterance in utterances
            ]
        await self.env.step(actions)

    def resolve_post_ids(self, posts: dict[int, list[str]]) -> dict[int, list[int]]:
        """Map each agent's just-published utterances back to post ids.

        Identical content from one agent is disambiguated by taking the most
        recent ids in ascending order, matching the order they were sent.
        """
        self._require_started()
        resolved: dict[int, list[int]] = {}
        with sqlite3.connect(self.db_path) as connection:
            for sender_id, utterances in posts.items():
                wanted = Counter(utterances)
                found: dict[str, list[int]] = {}
                for content, count in wanted.items():
                    rows = connection.execute(
                        "SELECT post_id FROM post WHERE user_id = ? AND content = ? "
                        "ORDER BY post_id DESC LIMIT ?",
                        (sender_id, content, count),
                    ).fetchall()
                    found[content] = sorted(int(row[0]) for row in rows)
                ordered: list[int] = []
                cursors: dict[str, int] = {}
                for utterance in utterances:
                    index = cursors.get(utterance, 0)
                    cursors[utterance] = index + 1
                    ids = found.get(utterance, [])
                    ordered.append(ids[index] if index < len(ids) else None)
                resolved[sender_id] = ordered
        return resolved

    async def comment_batch(self, comments: dict[int, list[tuple[int, str]]]) -> None:
        self._require_started()
        if not comments:
            return
        actions: dict[Any, Any] = {}
        for listener_id, items in comments.items():
            agent = self.env.agent_graph.get_agent(listener_id)
            actions[agent] = [
                self._manual_action(
                    action_type=self._action_type.CREATE_COMMENT,
                    action_args={"post_id": post_id, "content": content},
                )
                for post_id, content in items
            ]
        await self.env.step(actions)

    async def like_batch(self, likes: dict[int, list[int]]) -> None:
        self._require_started()
        if not likes:
            return
        actions: dict[Any, Any] = {}
        for listener_id, post_ids in likes.items():
            agent = self.env.agent_graph.get_agent(listener_id)
            actions[agent] = [
                self._manual_action(
                    action_type=self._action_type.LIKE_POST,
                    action_args={"post_id": post_id},
                )
                for post_id in post_ids
            ]
        await self.env.step(actions)

    async def publish(self, sender_id: int, utterance: str) -> int:
        self._require_started()
        agent = self.env.agent_graph.get_agent(sender_id)
        action = self._manual_action(
            action_type=self._action_type.CREATE_POST,
            action_args={"content": utterance},
        )
        await self.env.step({agent: action})
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT post_id FROM post WHERE user_id = ? AND content = ? "
                "ORDER BY post_id DESC LIMIT 1",
                (sender_id, utterance),
            ).fetchone()
        if row is None:
            raise RuntimeError("OASIS did not persist the newly created post")
        return int(row[0])

    async def like(self, listener_id: int, post_id: int) -> None:
        self._require_started()
        agent = self.env.agent_graph.get_agent(listener_id)
        action = self._manual_action(
            action_type=self._action_type.LIKE_POST,
            action_args={"post_id": post_id},
        )
        await self.env.step({agent: action})

    async def comment(self, listener_id: int, post_id: int, content: str) -> None:
        self._require_started()
        agent = self.env.agent_graph.get_agent(listener_id)
        action = self._manual_action(
            action_type=self._action_type.CREATE_COMMENT,
            action_args={"post_id": post_id, "content": content},
        )
        await self.env.step({agent: action})

    def feed(self, agent_id: int, limit: int = 10) -> list[tuple[int, int, str]]:
        """Posts OASIS's recommender currently shows this agent.

        Returns (post_id, author_id, content), newest first, excluding the
        agent's own posts.
        """
        self._require_started()
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT post.post_id, post.user_id, post.content FROM rec "
                "JOIN post ON post.post_id = rec.post_id "
                "WHERE rec.user_id = ? AND post.user_id != ? "
                "ORDER BY post.post_id DESC LIMIT ?",
                (agent_id, agent_id, limit),
            ).fetchall()
        return [(int(post), int(author), str(content)) for post, author, content in rows]

    async def close(self) -> None:
        if self.env is not None:
            await self.env.close()
            self.env = None
        if self._previous_openai_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = self._previous_openai_key

    def _require_started(self) -> None:
        if self.env is None:
            raise RuntimeError("OASIS social layer has not been started")


def _profiles(population_size: int) -> list[dict[str, object]]:
    return [
        {
            "username": f"culture_{agent_id}",
            "bio": "Participates in a cooperative reference-game community.",
            "persona": "Learns useful local communication conventions from public outcomes.",
            "age": 30,
            "gender": "unspecified",
            "mbti": "INTP",
            "country": "simulation",
        }
        for agent_id in range(population_size)
    ]
