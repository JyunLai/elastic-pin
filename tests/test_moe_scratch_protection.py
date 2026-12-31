import heapq
from types import SimpleNamespace
from elastic_pin.moe import MoEExpertSlabCache


def test_alloc_or_evict_never_aliases_inflight_scratch_slots():
    """When many cold experts miss in one batch, in-flight scratch slots must never be reused."""
    cache = MoEExpertSlabCache.__new__(MoEExpertSlabCache)
    cache.eviction_policy = "lfu_decay"
    cache._free_slots = []
    cache._slots = [SimpleNamespace(slot_id=i, expert_key=None) for i in range(6)]
    cache._scratch_slots = cache._slots[2:]  # 4 scratch slots: ids 2, 3, 4, 5
    cache._scratch_cursor = 0
    cache._key_to_slot = {(0, 0): 0, (0, 1): 1}
    cache._lfu_freq = {(0, 0): 50, (0, 1): 50}
    cache._lfu_seq = {(0, 0): 1, (0, 1): 2}
    cache._victim_heap = [(50, 1, (0, 0)), (50, 2, (0, 1))]
    heapq.heapify(cache._victim_heap)
    cache._stat_vram_evictions = 0

    protected = set()
    used_scratch = set()
    assigned = []

    # 8 cold misses (freq=1 < victim freq=50): only 4 distinct scratch slots may be handed out
    for eidx in range(10, 18):
        key = (0, eidx)
        cache._lfu_freq[key] = 1
        slot, admit = cache._alloc_or_evict_slot(
            protected, incoming_key=key, allow_scratch=True, used_scratch_ids=used_scratch
        )
        if slot is not None:
            assert not admit
            assert slot.slot_id not in used_scratch, f"Aliased scratch slot {slot.slot_id}"
            used_scratch.add(slot.slot_id)
            assigned.append(slot.slot_id)

    assert len(assigned) == 4
    assert set(assigned) == {2, 3, 4, 5}
    # Hot residents must remain untouched
    assert set(cache._key_to_slot.keys()) == {(0, 0), (0, 1)}
    assert cache._stat_vram_evictions == 0
