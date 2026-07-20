import sqlite3

import pytest

from langsim.oasis_layer import OasisSocialLayer


@pytest.mark.asyncio
async def test_oasis_records_posts_likes_comments_follows_and_feeds(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0), (2, 3), (3, 2)])
    try:
        post_id = await layer.publish(sender_id=0, utterance="ba kef")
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

    assert post == ("ba kef",)
    assert likes == (1,)
    assert comments == ("c2",)
    assert follows[0] >= 4
    assert any(entry[0] == post_id and entry[1] == 0 for entry in feed)


@pytest.mark.asyncio
async def test_feed_excludes_the_agents_own_posts(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0)])
    try:
        post_id = await layer.publish(sender_id=0, utterance="zu mi")
        own_feed = layer.feed(agent_id=0)
    finally:
        await layer.close()
    assert all(entry[0] != post_id for entry in own_feed)
