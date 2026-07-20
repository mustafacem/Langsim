"""Minimal, verified OASIS integration for public language events."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable


class OasisUnavailable(RuntimeError):
    pass


class OasisSocialLayer:
    """Records constrained messages through OASIS's Reddit environment.

    Language decisions happen outside OASIS so every outgoing utterance can be
    validated. OASIS remains the authoritative social platform: it signs users
    up, persists posts/likes/traces, and updates recommendation state on every
    action through `env.step`.
    """

    def __init__(self, run_directory: Path, population_size: int) -> None:
        self.run_directory = run_directory
        self.population_size = population_size
        self.db_path = run_directory / "oasis.db"
        self.env: Any | None = None
        self._oasis: Any | None = None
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
        # request with it. Do not map an OpenRouter credential here: the direct
        # OpenRouter policy in `agents.py` is the only LLM caller.
        self._previous_openai_key = os.environ.get("OPENAI_API_KEY")
        if not self._previous_openai_key:
            os.environ["OPENAI_API_KEY"] = "manual-oasis-actions-only"
        graph = await generate_reddit_agent_graph(
            profile_path=str(profiles_path),
            model=None,
            available_actions=[ActionType.CREATE_POST, ActionType.LIKE_POST],
        )
        for source, target in edges:
            graph.add_edge(source, target)
        self.env = oasis.make(
            agent_graph=graph,
            platform=oasis.DefaultPlatformType.REDDIT,
            database_path=str(self.db_path),
            semaphore=4,
        )
        self._oasis = oasis
        self._action_type = ActionType
        self._manual_action = ManualAction
        await self.env.reset()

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
