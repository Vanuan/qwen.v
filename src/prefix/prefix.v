// Prefix-cache bookkeeping, independent of CUDA/model state.
//
// Slot 0 is reserved for the system/tools prefix snapshot. Slots 1..N-1 are a
// ring of completed-turn snapshots. The buffers themselves live in
// `src/prefix_cache.v`; this module only tracks positions/validity.
module prefix

pub const max_snapshots = 2

pub struct Snapshot {
pub mut:
	pos    int
	valid  bool
	system bool
}

pub struct Index {
pub mut:
	slots     [max_snapshots]Snapshot
	next_turn int = 1
}

/// Longest common prefix length of two token-id sequences.
pub fn common_prefix(a []u32, b []u32) int {
	n := if a.len < b.len { a.len } else { b.len }
	mut i := 0
	for i < n {
		if a[i] != b[i] {
			break
		}
		i++
	}
	return i
}

pub fn (mut idx Index) clear() {
	idx.slots = [max_snapshots]Snapshot{}
	idx.next_turn = 1
}

pub fn (idx &Index) has(pos int, system bool) bool {
	for slot in idx.slots {
		if slot.valid && slot.pos == pos && slot.system == system {
			return true
		}
	}
	return false
}

/// Returns the storage slot to write. Reuses an existing snapshot at the same
/// position; otherwise overwrites the next turn slot (slot 0 is system-only).
pub fn (mut idx Index) add(pos int, system bool) int {
	if system {
		idx.slots[0] = Snapshot{
			pos:    pos
			valid:  true
			system: true
		}
		return 0
	}
	for i in 1 .. max_snapshots {
		if idx.slots[i].valid && idx.slots[i].pos == pos {
			return i
		}
	}
	slot := idx.next_turn
	idx.next_turn++
	if idx.next_turn >= max_snapshots {
		idx.next_turn = 1
	}
	idx.slots[slot] = Snapshot{
		pos:    pos
		valid:  true
		system: false
	}
	return slot
}

/// Highest valid snapshot with `pos <= limit`, or none.
pub fn (idx &Index) best(limit int) ?int {
	mut best_pos := -1
	mut best_slot := -1
	for i in 0 .. max_snapshots {
		slot := idx.slots[i]
		if slot.valid && slot.pos <= limit && slot.pos > best_pos {
			best_pos = slot.pos
			best_slot = i
		}
	}
	if best_slot < 0 {
		return none
	}
	return best_slot
}

/// Invalidate snapshots that belong to a history diverging before `limit`.
pub fn (mut idx Index) invalidate_after(limit int) {
	for i in 0 .. max_snapshots {
		if idx.slots[i].valid && idx.slots[i].pos > limit {
			idx.slots[i].valid = false
		}
	}
}
