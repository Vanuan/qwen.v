module prefix

fn test_common_prefix() {
	assert common_prefix([u32(1), 2, 3, 4], [u32(1), 2, 9]) == 2
	assert common_prefix([u32(1), 2], [u32(1), 2]) == 2
	assert common_prefix([u32(1)], [u32(2), 2]) == 0
	assert common_prefix([]u32{}, [u32(1)]) == 0
}

fn test_system_slot_is_reserved() {
	mut idx := Index{}
	system := idx.add(64, true)
	assert system == 0
	assert idx.slots[0].valid
	assert idx.has(64, true)

	turn1 := idx.add(128, false)
	assert turn1 == 1
	// The turn ring has one slot: the latest turn replaces the previous one.
	turn2 := idx.add(192, false)
	assert turn2 == 1
	assert idx.slots[1].pos == 192
	// The system snapshot survives turn overwrites.
	assert idx.slots[0].valid
	assert idx.has(64, true)
}

fn test_best_at_or_before_and_invalidations() {
	mut idx := Index{}
	idx.add(64, true)
	idx.add(128, false)
	idx.add(192, false) // replaces the turn slot

	assert idx.best(200)? == 1
	assert idx.best(192)? == 1
	assert idx.best(127)? == 0
	assert idx.best(63) == none

	idx.invalidate_after(128)
	assert idx.best(200)? == 0
	assert idx.has(64, true)
	assert !idx.has(192, false)
}

fn test_duplicate_positions_are_reused() {
	mut idx := Index{}
	a := idx.add(50, false)
	b := idx.add(50, false)
	assert a == b
}
