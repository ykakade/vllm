# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`KVCacheManager.prefix_cache_version` and the prefix-cache change log."""

import random

import pytest

from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE,
    _allocate_scheduled,
    make_hisparse_kv_cache_manager,
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_block_hash,
    init_none_hash,
    make_block_hash_with_group_id,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def _manager(num_blocks: int = 11, **kwargs):
    return make_kv_cache_manager(
        make_kv_cache_config(BLOCK_SIZE, num_blocks),
        max_model_len=8192,
        hash_block_size=BLOCK_SIZE,
        **kwargs,
    )


def _request(request_id: str, tokens: list[int]):
    return make_request(request_id, tokens, BLOCK_SIZE, sha256)


def _run(manager, request) -> None:
    """Look up, allocate and cache the whole prompt of `request`."""
    blocks, num_hit_tokens, _ = manager.get_computed_blocks(request)
    assert (
        manager.allocate_slots(
            request, request.num_tokens - num_hit_tokens, num_hit_tokens, blocks
        )
        is not None
    )


def _cached_hashes(pool: BlockPool) -> dict[bytes, int]:
    """The block id that every cached hash resolves to."""
    cache = pool.cached_block_hash_to_block
    return {key: cache.get_one_block(key).block_id for key in cache._cache}


def test_version_moves_on_insert_and_evict_only():
    manager = _manager(num_blocks=4, enable_kv_cache_events=False)
    request = _request("0", list(range(10)))
    start = manager.prefix_cache_version

    # Lookups that miss do not move the counter.
    assert manager.get_num_cached_tokens(request) == 0
    assert manager.prefix_cache_version == start

    # Two full blocks are cached; the partial one is not.
    _run(manager, request)
    cached = manager.prefix_cache_version
    assert cached == start + 2

    # Neither freeing, hitting nor deprioritizing cached blocks changes an answer.
    manager.free(request)
    assert manager.get_num_cached_tokens(_request("1", list(range(10)))) == 8
    manager.deprioritize_block_ids([1, 2])
    manager.new_step_starts()
    assert manager.prefix_cache_version == cached

    # Allocating all three blocks evicts both cached ones.
    other = _request("2", list(range(100, 109)))
    assert manager.allocate_slots(other, 9, delay_cache_blocks=True) is not None
    assert manager.prefix_cache_version == cached + 2


def test_version_ignores_duplicates_until_the_answer_changes():
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=BLOCK_SIZE)
    key = make_block_hash_with_group_id(BlockHash(b"a"), 0)
    first, second, third = pool.blocks[1:4]
    changes = pool.prefix_cache_changes

    pool._insert_block_hash(key, first, num_tokens=BLOCK_SIZE)
    assert changes.version == 1
    # The same entry again, and duplicates of it, keep the first block.
    pool._insert_block_hash(key, first, num_tokens=BLOCK_SIZE)
    pool._insert_block_hash(key, second, num_tokens=BLOCK_SIZE)
    pool._insert_block_hash(key, third, num_tokens=BLOCK_SIZE)
    assert changes.version == 1

    pool.evict_blocks({second.block_id})
    assert pool.get_cached_block(BlockHash(b"a"), [0]) == [first]
    assert changes.version == 1

    pool.evict_blocks({first.block_id})
    assert pool.get_cached_block(BlockHash(b"a"), [0]) == [third]
    assert changes.version == 2

    # An uncached block has nothing to evict.
    pool.evict_blocks({first.block_id})
    assert changes.version == 2


def test_move_block_hashes_moves_the_version():
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=BLOCK_SIZE)
    pool.prefix_cache_changes.enable_log(8)
    key = make_block_hash_with_group_id(BlockHash(b"a"), 0)
    src, dst = pool.blocks[1:3]
    pool._insert_block_hash(key, src, num_tokens=BLOCK_SIZE)
    version = pool.prefix_cache_changes.version

    pool.move_block_hashes(src, dst)

    assert pool.get_cached_block(BlockHash(b"a"), [0]) == [dst]
    assert pool.prefix_cache_changes.version > version
    assert pool.prefix_cache_changes.since(version) == {b"a"}


def test_reset_prefix_cache_invalidates_every_version():
    manager = _manager()
    manager.enable_prefix_cache_change_log(100)
    request = _request("0", list(range(8)))
    _run(manager, request)
    version = manager.prefix_cache_version

    # A reset that fails leaves the cache, and so the counter, alone.
    assert not manager.reset_prefix_cache()
    assert manager.prefix_cache_version == version

    manager.free(request)
    assert manager.reset_prefix_cache()
    reset_version = manager.prefix_cache_version
    assert reset_version > version
    assert manager.get_prefix_cache_changes(version) is None
    assert manager.get_prefix_cache_changes(reset_version) == set()

    # Clearing an empty cache changes no answer.
    assert manager.reset_prefix_cache()
    assert manager.prefix_cache_version == reset_version

    # The log works again for versions after the reset.
    _run(manager, request)
    assert manager.get_prefix_cache_changes(reset_version) == set(request.block_hashes)
    assert manager.get_prefix_cache_changes(version) is None


def test_change_log_reports_touched_hashes():
    manager = _manager()
    first = _request("0", list(range(8)))
    second = _request("1", list(range(100, 108)))
    start = manager.prefix_cache_version

    # Off by default: only an unmoved counter has a known answer.
    assert manager.get_prefix_cache_changes(start) == set()
    _run(manager, first)
    assert manager.get_prefix_cache_changes(start) is None

    # The log cannot tell what happened before it was enabled.
    manager.enable_prefix_cache_change_log(3)
    version = manager.prefix_cache_version
    assert manager.get_prefix_cache_changes(start) is None
    assert manager.get_prefix_cache_changes(version) == set()

    _run(manager, second)
    assert manager.get_prefix_cache_changes(version) == set(second.block_hashes)
    assert manager.get_prefix_cache_changes(version + 1) == {second.block_hashes[1]}

    # Past `max_entries` changes, the oldest version is no longer covered.
    third = _request("2", list(range(200, 208)))
    _run(manager, third)
    assert manager.get_prefix_cache_changes(version) is None
    assert manager.get_prefix_cache_changes(version + 1) == {
        second.block_hashes[1],
        *third.block_hashes,
    }


def test_change_log_rejects_bad_arguments():
    manager = _manager()
    with pytest.raises(ValueError, match="max_entries"):
        manager.enable_prefix_cache_change_log(0)
    with pytest.raises(ValueError, match="newer"):
        manager.get_prefix_cache_changes(manager.prefix_cache_version + 1)


@pytest.mark.parametrize("max_entries", [4, 1000])
@pytest.mark.parametrize("seed", range(5))
def test_reused_lookups_match_fresh_ones(seed: int, max_entries: int):
    """Under random traffic with evictions, duplicates and resets, a lookup kept
    while the counter or the log allows it equals a fresh one."""
    rng = random.Random(seed)
    manager = _manager(num_blocks=17)
    manager.enable_prefix_cache_change_log(max_entries)
    pool = manager.block_pool
    # Prompts share prefixes, so they hit and duplicate each other's blocks.
    prompts = [
        [family] * BLOCK_SIZE * shared + list(range(tail, tail + BLOCK_SIZE + 1))
        for family in range(3)
        for shared in (1, 2, 3)
        for tail in (100, 200)
    ]
    waiting = [_request(f"w{i}", prompt) for i, prompt in enumerate(prompts)]
    kept = {}
    running = []
    num_reused = num_reused_after_change = 0
    snapshot, snapshot_version = _cached_hashes(pool), manager.prefix_cache_version

    for step in range(300):
        manager.new_step_starts()
        request = _request(f"r{step}", rng.choice(prompts))
        if rng.random() < 0.02:
            for old in running:
                manager.free(old)
            running.clear()
            assert manager.reset_prefix_cache()
        elif len(running) < 3:
            _run(manager, request)
            running.append(request)
        else:
            manager.free(running.pop(rng.randrange(len(running))))

        current, version = _cached_hashes(pool), manager.prefix_cache_version
        changes = manager.get_prefix_cache_changes(snapshot_version)
        differing = {
            get_block_hash(key)
            for key in snapshot.keys() | current.keys()
            if snapshot.get(key) != current.get(key)
        }
        assert version > snapshot_version or not differing
        assert changes is None or differing <= changes
        snapshot, snapshot_version = current, version

        for request in rng.sample(waiting, 6):
            hit_length = manager.get_num_cached_tokens(request)
            if request.request_id in kept:
                kept_version, kept_length = kept[request.request_id]
                changes = manager.get_prefix_cache_changes(kept_version)
                if changes is not None and changes.isdisjoint(request.block_hashes):
                    assert kept_length == hit_length
                    num_reused += 1
                    num_reused_after_change += kept_version != version
            kept[request.request_id] = (version, hit_length)

    assert num_reused
    if max_entries == 1000:
        assert num_reused_after_change


def test_hisparse_host_pool_shares_the_version():
    """HiSparse lookups also probe the host pool, so its changes count too."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    host_manager = next(
        m
        for m in manager.coordinator.single_type_managers
        if m.block_pool is not manager.block_pool
    )
    host_pool = host_manager.block_pool
    assert host_pool.prefix_cache_changes is manager.block_pool.prefix_cache_changes

    manager.enable_prefix_cache_change_log(100)
    version = manager.prefix_cache_version
    request = make_request(
        "0", list(range(2 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert _allocate_scheduled(manager, request, 2 * HISPARSE_BLOCK_SIZE) is not None
    assert manager.prefix_cache_version > version

    key = make_block_hash_with_group_id(
        BlockHash(b"host"), host_manager.kv_cache_group_id
    )
    block = host_pool.get_new_blocks(1)[0]
    version = manager.prefix_cache_version
    host_pool._insert_block_hash(key, block, num_tokens=HISPARSE_BLOCK_SIZE)
    assert manager.prefix_cache_version == version + 1
    assert manager.get_prefix_cache_changes(version) == {b"host"}
