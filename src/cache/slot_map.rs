//! Per-account storage maps shared between snapshots.
//!
//! Small accounts keep one flat `Arc<HashMap>`. An account above
//! [`SHARD_THRESHOLD`] slots (a singleton such as the Uniswap V4 `PoolManager`)
//! is split into independently shared maps keyed by the low bits of the slot, so
//! a snapshot that changes a few slots copies only the shards they fall into
//! instead of the whole account. The shard count is a power of two that grows
//! with the account, keeping about [`SHARD_SLOTS`] slots per shard at most.

use std::collections::HashMap;
use std::sync::Arc;

use alloy_primitives::U256;

/// Fewest shards of a sharded map.
const SHARDS: usize = 1024;
const SHARD_THRESHOLD: usize = 8192;
/// Most slots per shard, on average.
const SHARD_SLOTS: usize = 64;

type Shard = Arc<HashMap<U256, U256>>;

/// One slot write: `None` removes the slot.
pub(crate) type SlotUpdate = (U256, Option<U256>);

pub(crate) struct Sharded {
    shards: Vec<Shard>,
    len: usize,
}

/// Immutable slot map of one account, cheap to clone and to derive from.
#[derive(Clone)]
pub(crate) enum SlotMap {
    Flat(Shard),
    Sharded(Arc<Sharded>),
}

/// Index of the shard holding `slot`; `shards` is a power of two.
fn shard_of(slot: &U256, shards: usize) -> usize {
    slot.as_limbs()[0] as usize & (shards - 1)
}

/// Shard count for a new map of `len` slots; one shard means flat.
fn shards_for(len: usize) -> usize {
    if len < SHARD_THRESHOLD {
        return 1;
    }
    len.div_ceil(SHARD_SLOTS).next_power_of_two().max(SHARDS)
}

/// Shard count after a map of `current` shards changed to `len` slots: grows at
/// once, shrinks only when twice the slots would fit too.
fn next_shards(current: usize, len: usize) -> usize {
    let needed = shards_for(len);
    if needed >= current {
        needed
    } else {
        shards_for(len * 2).min(current)
    }
}

impl SlotMap {
    pub(crate) fn get(&self, slot: &U256) -> Option<&U256> {
        match self {
            SlotMap::Flat(map) => map.get(slot),
            SlotMap::Sharded(sharded) => sharded.shards[shard_of(slot, sharded.shards.len())].get(slot),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            SlotMap::Flat(map) => map.len(),
            SlotMap::Sharded(sharded) => sharded.len,
        }
    }

    fn shard_count(&self) -> usize {
        match self {
            SlotMap::Flat(_) => 1,
            SlotMap::Sharded(sharded) => sharded.shards.len(),
        }
    }

    pub(crate) fn keys(&self) -> Box<dyn Iterator<Item = &U256> + '_> {
        match self {
            SlotMap::Flat(map) => Box::new(map.keys()),
            SlotMap::Sharded(sharded) => Box::new(sharded.shards.iter().flat_map(|s| s.keys())),
        }
    }

    pub(crate) fn iter(&self) -> Box<dyn Iterator<Item = (&U256, &U256)> + '_> {
        match self {
            SlotMap::Flat(map) => Box::new(map.iter()),
            SlotMap::Sharded(sharded) => Box::new(sharded.shards.iter().flat_map(|s| s.iter())),
        }
    }

    /// True when both handles share the same allocation (no content comparison).
    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &SlotMap) -> bool {
        match (self, other) {
            (SlotMap::Flat(a), SlotMap::Flat(b)) => Arc::ptr_eq(a, b),
            (SlotMap::Sharded(a), SlotMap::Sharded(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Number of shards of `self` and `other` that are the same allocation.
    #[cfg(test)]
    pub(crate) fn shared_shards(&self, other: &SlotMap) -> usize {
        match (self, other) {
            (SlotMap::Sharded(a), SlotMap::Sharded(b)) => a
                .shards
                .iter()
                .zip(&b.shards)
                .filter(|(x, y)| Arc::ptr_eq(x, y))
                .count(),
            _ => 0,
        }
    }

    pub(crate) fn same_entries(&self, other: &SlotMap) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }

    /// Build a map from `entries`, sharded when large.
    pub(crate) fn from_entries<'a>(
        len: usize,
        entries: impl Iterator<Item = (&'a U256, &'a U256)>,
    ) -> SlotMap {
        Self::build(shards_for(len), len, entries)
    }

    fn build<'a>(
        count: usize,
        len: usize,
        entries: impl Iterator<Item = (&'a U256, &'a U256)>,
    ) -> SlotMap {
        if count == 1 {
            return SlotMap::Flat(Arc::new(entries.map(|(k, v)| (*k, *v)).collect()));
        }

        let mut shards: Vec<HashMap<U256, U256>> = (0..count)
            .map(|_| HashMap::with_capacity(len / count + 1))
            .collect();
        entries.for_each(|(k, v)| {
            shards[shard_of(k, count)].insert(*k, *v);
        });

        SlotMap::Sharded(Arc::new(Sharded {
            shards: shards.into_iter().map(Arc::new).collect(),
            len,
        }))
    }

    /// The map holding exactly `entries`, reusing every allocation of `prev`
    /// whose content is unchanged. `len` is `entries`' length.
    pub(crate) fn refreshed<'a, I>(prev: Option<&SlotMap>, len: usize, entries: I) -> SlotMap
    where
        I: Iterator<Item = (&'a U256, &'a U256)> + Clone,
    {
        let Some(prev) = prev else {
            return SlotMap::from_entries(len, entries);
        };

        let count = next_shards(prev.shard_count(), len);
        match prev {
            SlotMap::Flat(prev_map) if count == 1 => {
                let unchanged = prev_map.len() == len
                    && entries
                        .clone()
                        .all(|(slot, value)| prev_map.get(slot) == Some(value));
                if unchanged {
                    SlotMap::Flat(Arc::clone(prev_map))
                } else {
                    SlotMap::build(count, len, entries)
                }
            }
            SlotMap::Sharded(prev_sharded) if count == prev_sharded.shards.len() => {
                Self::refresh_sharded(prev_sharded, len, entries)
            }
            _ => SlotMap::build(count, len, entries),
        }
    }

    fn refresh_sharded<'a, I>(prev: &Arc<Sharded>, len: usize, entries: I) -> SlotMap
    where
        I: Iterator<Item = (&'a U256, &'a U256)> + Clone,
    {
        let shard_count = prev.shards.len();
        let mut counts = vec![0usize; shard_count];
        let mut changed = vec![false; shard_count];
        entries.clone().for_each(|(slot, value)| {
            let shard = shard_of(slot, shard_count);
            counts[shard] += 1;
            changed[shard] |= prev.shards[shard].get(slot) != Some(value);
        });
        counts
            .iter()
            .zip(&prev.shards)
            .zip(changed.iter_mut())
            .for_each(|((count, shard), changed)| *changed |= *count != shard.len());

        let mut rebuilt: Vec<Option<HashMap<U256, U256>>> = changed
            .iter()
            .zip(&counts)
            .map(|(changed, count)| changed.then(|| HashMap::with_capacity(*count)))
            .collect();
        entries.for_each(|(slot, value)| {
            if let Some(shard) = &mut rebuilt[shard_of(slot, shard_count)] {
                shard.insert(*slot, *value);
            }
        });

        let shards = rebuilt
            .into_iter()
            .zip(&prev.shards)
            .map(|(rebuilt, old)| rebuilt.map_or_else(|| Arc::clone(old), Arc::new))
            .collect();

        SlotMap::Sharded(Arc::new(Sharded { shards, len }))
    }

    /// `self` with `updates` applied, copying only the shards they change.
    pub(crate) fn patched(&self, updates: &[SlotUpdate]) -> SlotMap {
        let changes: Vec<&SlotUpdate> = updates
            .iter()
            .filter(|(slot, value)| self.get(slot) != value.as_ref())
            .collect();
        if changes.is_empty() {
            return self.clone();
        }

        let mut shards = match self {
            SlotMap::Flat(map) => vec![Arc::clone(map)],
            SlotMap::Sharded(sharded) => sharded.shards.clone(),
        };
        let count = shards.len();
        let mut len = self.len();
        for (slot, value) in changes {
            // `self` still holds every shard, so the first write copies it.
            let shard = Arc::make_mut(&mut shards[shard_of(slot, count)]);
            let previous = match value {
                Some(value) => shard.insert(*slot, *value),
                None => shard.remove(slot),
            };
            len = len + usize::from(value.is_some()) - usize::from(previous.is_some());
        }

        let next = next_shards(count, len);
        if next != count {
            return Self::build(next, len, shards.iter().flat_map(|shard| shard.iter()));
        }

        match self {
            SlotMap::Flat(_) => SlotMap::Flat(shards.swap_remove(0)),
            SlotMap::Sharded(_) => SlotMap::Sharded(Arc::new(Sharded { shards, len })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(i: u64) -> U256 {
        U256::from(i).wrapping_mul(U256::from(0x9e37_79b9_7f4a_7c15u64))
    }

    fn big_map(n: u64) -> HashMap<U256, U256> {
        (0..n).map(|i| (slot(i), U256::from(i))).collect()
    }

    #[test]
    fn small_unchanged_map_is_reused_and_changed_one_is_not() {
        let map: HashMap<U256, U256> = big_map(10);
        let first = SlotMap::refreshed(None, map.len(), map.iter());
        let same = SlotMap::refreshed(Some(&first), map.len(), map.iter());
        assert!(first.ptr_eq(&same));

        let mut edited = map.clone();
        edited.insert(slot(3), U256::MAX);
        let next = SlotMap::refreshed(Some(&first), edited.len(), edited.iter());
        assert!(!first.ptr_eq(&next));
        assert_eq!(next.get(&slot(3)), Some(&U256::MAX));
        assert_eq!(first.get(&slot(3)), Some(&U256::from(3)));
    }

    #[test]
    fn large_map_copies_only_changed_shards() {
        let map = big_map(20_000);
        let first = SlotMap::refreshed(None, map.len(), map.iter());
        assert!(matches!(first, SlotMap::Sharded(_)));

        let mut edited = map.clone();
        edited.insert(slot(7), U256::MAX);
        edited.remove(&slot(9));
        edited.insert(slot(50_000), U256::from(1));
        let next = SlotMap::refreshed(Some(&first), edited.len(), edited.iter());

        assert_eq!(next.len(), edited.len());
        assert!(next.iter().all(|(k, v)| edited.get(k) == Some(v)));
        assert!(first.shared_shards(&next) >= SHARDS - 3);
        assert_eq!(first.get(&slot(9)), Some(&U256::from(9)));
        assert_eq!(next.get(&slot(9)), None);
    }

    #[test]
    fn patched_matches_refreshed() {
        let map = big_map(20_000);
        let first = SlotMap::refreshed(None, map.len(), map.iter());

        let updates = vec![
            (slot(7), Some(U256::MAX)),
            (slot(9), None),
            (slot(50_000), Some(U256::from(1))),
            (slot(60_000), None),
        ];
        let patched = first.patched(&updates);

        let mut edited = map.clone();
        edited.insert(slot(7), U256::MAX);
        edited.remove(&slot(9));
        edited.insert(slot(50_000), U256::from(1));
        let refreshed = SlotMap::from_entries(edited.len(), edited.iter());

        assert!(patched.same_entries(&refreshed));
        assert!(first.shared_shards(&patched) >= SHARDS - 4);
    }

    #[test]
    fn patched_flat_map_leaves_the_original_and_shares_on_no_change() {
        let map = big_map(10);
        let first = SlotMap::from_entries(map.len(), map.iter());

        let same = first.patched(&[(slot(3), Some(U256::from(3))), (slot(99), None)]);
        assert!(first.ptr_eq(&same));

        let next = first.patched(&[(slot(3), Some(U256::MAX)), (slot(4), None)]);
        assert_eq!(next.len(), 9);
        assert_eq!(next.get(&slot(3)), Some(&U256::MAX));
        assert_eq!(next.get(&slot(4)), None);
        assert!(first.same_entries(&SlotMap::from_entries(map.len(), map.iter())));
    }

    #[test]
    fn shard_count_grows_with_the_account_and_shrinks_with_a_gap() {
        assert_eq!(shards_for(SHARD_THRESHOLD - 1), 1);
        assert_eq!(shards_for(SHARD_THRESHOLD), SHARDS);
        assert_eq!(shards_for(SHARDS * SHARD_SLOTS), SHARDS);
        assert_eq!(shards_for(SHARDS * SHARD_SLOTS + 1), 2 * SHARDS);
        assert_eq!(shards_for(1_700_000), 32_768);

        assert_eq!(next_shards(SHARDS, SHARD_THRESHOLD - 1), SHARDS);
        assert_eq!(next_shards(SHARDS, SHARD_THRESHOLD / 2 - 1), 1);
        assert_eq!(next_shards(2 * SHARDS, SHARDS * SHARD_SLOTS), 2 * SHARDS);
        assert_eq!(next_shards(2 * SHARDS, SHARDS * SHARD_SLOTS / 2), SHARDS);
    }

    #[test]
    fn growing_past_a_shard_boundary_keeps_content_and_the_old_map() {
        let limit = (SHARDS * SHARD_SLOTS) as u64;
        let map = big_map(limit);
        let first = SlotMap::from_entries(map.len(), map.iter());
        assert_eq!(first.shard_count(), SHARDS);

        let added: Vec<SlotUpdate> = (limit..limit + 10)
            .map(|i| (slot(i), Some(U256::from(i))))
            .collect();
        let grown_map = big_map(limit + 10);
        let expected = SlotMap::from_entries(grown_map.len(), grown_map.iter());
        let patched = first.patched(&added);
        let refreshed = SlotMap::refreshed(Some(&first), grown_map.len(), grown_map.iter());
        [&patched, &refreshed].into_iter().for_each(|grown| {
            assert_eq!(grown.shard_count(), 2 * SHARDS);
            assert!(grown.same_entries(&expected));
        });

        assert!(first.same_entries(&SlotMap::from_entries(map.len(), map.iter())));
        assert_eq!(first.get(&slot(limit)), None);

        // Back below the boundary the count stays, so untouched shards are shared.
        let removed: Vec<SlotUpdate> = added.iter().map(|(slot, _)| (*slot, None)).collect();
        let shrunk = patched.patched(&removed);
        assert!(shrunk.same_entries(&first));
        assert!(patched.shared_shards(&shrunk) >= 2 * SHARDS - 10);
    }
}
