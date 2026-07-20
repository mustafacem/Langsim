import sqlite3

import pytest

from langsim.oasis_adapter import OasisSocialLayer


@pytest.mark.asyncio
async def test_oasis_records_a_valid_public_post_and_like(tmp_path) -> None:
    layer = OasisSocialLayer(tmp_path, population_size=4)
    await layer.start(edges=[(0, 1), (1, 0), (2, 3), (3, 2)])
    try:
        post_id = await layer.publish(sender_id=0, utterance="ba kef")
        await layer.like(listener_id=1, post_id=post_id)
    finally:
        await layer.close()

    with sqlite3.connect(tmp_path / "oasis.db") as connection:
        post = connection.execute(
            "SELECT content FROM post WHERE post_id = ?", (post_id,)
        ).fetchone()
        likes = connection.execute(
            "SELECT COUNT(*) FROM like WHERE post_id = ?", (post_id,)
        ).fetchone()
    assert post == ("ba kef",)
    assert likes == (1,)

