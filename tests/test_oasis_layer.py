import sqlite3

import pytest

from langsim.oasis_layer import OasisSocialLayer


@pytest.mark.asyncio
async def test_oasis_records_posts_likes_comments_follows_and_feeds(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0), (2, 3), (3, 2)])
    try:
        post_id = await layer.publish(sender_id=0, utterance="bagi kolu")
        await layer.comment(listener_id=1, post_id=post_id, content="c2")
        await layer.like(listener_id=1, post_id=post_id)
        feed = layer.feed(agent_id=1)
    finally:
        await layer.close()

    with sqlite3.connect(tmp_path / "oasis.db") as connection:
        post = connection.execute(
            "SELECT content FROM post WHERE post_id = ?", (post_id,)
        ).fetchone()
        likes = connection.execute(
            "SELECT COUNT(*) FROM like WHERE post_id = ?", (post_id,)
        ).fetchone()
        comments = connection.execute(
            "SELECT content FROM comment WHERE post_id = ?", (post_id,)
        ).fetchone()
        follows = connection.execute("SELECT COUNT(*) FROM follow").fetchone()

    assert post == ("bagi kolu",)
    assert likes == (1,)
    assert comments == ("c2",)
    assert follows[0] >= 4
    assert any(entry[0] == post_id and entry[1] == 0 for entry in feed)


@pytest.mark.asyncio
async def test_batched_epoch_publishes_and_resolves_every_post_id(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0), (2, 3), (3, 2)])
    try:
        # Agent 0 speaks three times in one epoch, twice with identical text:
        # ids must still map one-to-one and in order.
        posts = {0: ["bagi kolu", "mina ri", "bagi kolu"], 2: ["tinsa"]}
        await layer.publish_batch(posts)
        resolved = layer.resolve_post_ids(posts)

        merged = {1: [(resolved[0][0], "c1"), (resolved[0][1], "c2")]}
        await layer.comment_batch(merged)
        await layer.like_batch({1: [resolved[0][0], resolved[0][2]]})
    finally:
        await layer.close()

    assert len(resolved[0]) == 3 and len(set(resolved[0])) == 3
    assert all(post_id is not None for post_id in resolved[0])
    assert len(resolved[2]) == 1

    with sqlite3.connect(tmp_path / "oasis.db") as connection:
        contents = dict(
            connection.execute("SELECT post_id, content FROM post").fetchall()
        )
        likes = connection.execute("SELECT COUNT(*) FROM like").fetchone()[0]
        comments = connection.execute("SELECT COUNT(*) FROM comment").fetchone()[0]
    for post_id, expected in zip(resolved[0], posts[0]):
        assert contents[post_id] == expected
    assert likes == 2
    assert comments == 2


@pytest.mark.asyncio
async def test_feed_excludes_the_agents_own_posts(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0)])
    try:
        post_id = await layer.publish(sender_id=0, utterance="mina mi")
        own_feed = layer.feed(agent_id=0)
    finally:
        await layer.close()
    assert all(entry[0] != post_id for entry in own_feed)
