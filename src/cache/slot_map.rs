//! Per-account storage maps shared between snapshots.
//!
//! Small accounts keep one flat `Arc<HashMap>`. A large account (a singleton such
//! as the Uniswap V4 `PoolManager`) is split into independently shared maps keyed
//! by the low bits of the slot, so a snapshot that changes a few slots copies only
//! the shards they fall into instead of the whole account. [`StorageSharding`]
//! picks the shard count when a map is built; reads only use the map itself.

use std::collections::HashMap;
use std::sync::Arc;

use alloy_primitives::U256;

/// Bound on configured shard counts: a snapshot copies one pointer per shard.
const MAX_SHARDS: usize = 1 << 20;

/// How snapshots split the storage of large accounts into shared maps.
///
/// More shards copy less when many slots change at once, but make every changed
/// snapshot copy a longer pointer list. Reads return the same values either way.
/// Shard counts are rounded up to a power of two between 2 and 1,048,576.
/// Configure it on
/// [`EvmCacheBuilder::storage_sharding`](super::EvmCacheBuilder::storage_sharding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageSharding {
    /// Never shard: every account stays one flat `Arc<HashMap>`.
    Disabled,
    /// Shard accounts with at least `threshold` slots into `shards` maps.
    Fixed {
        /// Fewest slots of a sharded account; empty accounts stay flat.
        threshold: usize,
        /// Number of maps per sharded account.
        shards: usize,
    },
    /// Shard accounts with at least `threshold` slots starting at `min_shards`,
    /// growing as powers of two to keep at most `max_slots_per_shard` slots per
    /// shard on average.
    Growing {
        /// Fewest slots of a sharded account; empty accounts stay flat.
        threshold: usize,
        /// Fewest maps per sharded account.
        min_shards: usize,
        /// Most slots per map on average; 0 counts as 1.
        max_slots_per_shard: usize,
    },
}

impl Default for StorageSharding {
    fn default() -> Self {
        Self::Growing {
            threshold: 8192,
            min_shards: 1024,
            max_slots_per_shard: 128,
        }
    }
}

impl StorageSharding {
    /// Shard count for a new map of `len` slots; one shard means flat.
    fn shards_for(self, len: usize) -> usize {
        let (threshold, shards) = match self {
            Self::Disabled => return 1,
            Self::Fixed { threshold, shards } => (threshold, shards),
            Self::Growing {
                threshold,
                min_shards,
                max_slots_per_shard,
            } => (
                threshold,
                len.div_ceil(max_slots_per_shard.max(1)).max(min_shards),
            ),
        };
        if len < threshold.max(1) {
            return 1;
        }
        shards.clamp(2, MAX_SHARDS).next_power_of_two()
    }

    /// Shard count after a map of `current` shards changed to `len` slots: grows
    /// at once, shrinks only when twice the slots would fit too.
    fn next_shards(self, current: usize, len: usize) -> usize {
        let needed = self.shards_for(len);
        if needed >= current {
            needed
        } else {
            self.shards_for(len.saturating_mul(2)).min(current)
        }
    }
}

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

impl SlotMap {
    pub(crate) fn get(&self, slot: &U256) -> Option<&U256> {
        match self {
            SlotMap::Flat(map) => map.get(slot),
            SlotMap::Sharded(sharded) => {
                sharded.shards[shard_of(slot, sharded.shards.len())].get(slot)
            }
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
        sharding: StorageSharding,
        len: usize,
        entries: impl Iterator<Item = (&'a U256, &'a U256)>,
    ) -> SlotMap {
        Self::build(sharding.shards_for(len), len, entries)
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
    pub(crate) fn refreshed<'a, I>(
        sharding: StorageSharding,
        prev: Option<&SlotMap>,
        len: usize,
        entries: I,
    ) -> SlotMap
    where
        I: Iterator<Item = (&'a U256, &'a U256)> + Clone,
    {
        let Some(prev) = prev else {
            return SlotMap::from_entries(sharding, len, entries);
        };

        let count = sharding.next_shards(prev.shard_count(), len);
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
    pub(crate) fn patched(&self, sharding: StorageSharding, updates: &[SlotUpdate]) -> SlotMap {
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

        let next = sharding.next_shards(count, len);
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

    const SHARDS: usize = 1024;
    const SHARD_THRESHOLD: usize = 8192;
    const SHARD_SLOTS: usize = 128;
    const DEFAULT: StorageSharding = StorageSharding::Growing {
        threshold: SHARD_THRESHOLD,
        min_shards: SHARDS,
        max_slots_per_shard: SHARD_SLOTS,
    };

    fn slot(i: u64) -> U256 {
        U256::from(i).wrapping_mul(U256::from(0x9e37_79b9_7f4a_7c15u64))
    }

    fn big_map(n: u64) -> HashMap<U256, U256> {
        (0..n).map(|i| (slot(i), U256::from(i))).collect()
    }

    #[test]
    fn small_unchanged_map_is_reused_and_changed_one_is_not() {
        let map: HashMap<U256, U256> = big_map(10);
        let first = SlotMap::refreshed(DEFAULT, None, map.len(), map.iter());
        let same = SlotMap::refreshed(DEFAULT, Some(&first), map.len(), map.iter());
        assert!(first.ptr_eq(&same));

        let mut edited = map.clone();
        edited.insert(slot(3), U256::MAX);
        let next = SlotMap::refreshed(DEFAULT, Some(&first), edited.len(), edited.iter());
        assert!(!first.ptr_eq(&next));
        assert_eq!(next.get(&slot(3)), Some(&U256::MAX));
        assert_eq!(first.get(&slot(3)), Some(&U256::from(3)));
    }

    #[test]
    fn large_map_copies_only_changed_shards() {
        let map = big_map(20_000);
        let first = SlotMap::refreshed(DEFAULT, None, map.len(), map.iter());
        assert!(matches!(first, SlotMap::Sharded(_)));

        let mut edited = map.clone();
        edited.insert(slot(7), U256::MAX);
        edited.remove(&slot(9));
        edited.insert(slot(50_000), U256::from(1));
        let next = SlotMap::refreshed(DEFAULT, Some(&first), edited.len(), edited.iter());

        assert_eq!(next.len(), edited.len());
        assert!(next.iter().all(|(k, v)| edited.get(k) == Some(v)));
        assert!(first.shared_shards(&next) >= SHARDS - 3);
        assert_eq!(first.get(&slot(9)), Some(&U256::from(9)));
        assert_eq!(next.get(&slot(9)), None);
    }

    #[test]
    fn patched_matches_refreshed() {
        let map = big_map(20_000);
        let first = SlotMap::refreshed(DEFAULT, None, map.len(), map.iter());

        let updates = vec![
            (slot(7), Some(U256::MAX)),
            (slot(9), None),
            (slot(50_000), Some(U256::from(1))),
            (slot(60_000), None),
        ];
        let patched = first.patched(DEFAULT, &updates);

        let mut edited = map.clone();
        edited.insert(slot(7), U256::MAX);
        edited.remove(&slot(9));
        edited.insert(slot(50_000), U256::from(1));
        let refreshed = SlotMap::from_entries(DEFAULT, edited.len(), edited.iter());

        assert!(patched.same_entries(&refreshed));
        assert!(first.shared_shards(&patched) >= SHARDS - 4);
    }

    #[test]
    fn patched_flat_map_leaves_the_original_and_shares_on_no_change() {
        let map = big_map(10);
        let first = SlotMap::from_entries(DEFAULT, map.len(), map.iter());

        let same = first.patched(DEFAULT, &[(slot(3), Some(U256::from(3))), (slot(99), None)]);
        assert!(first.ptr_eq(&same));

        let next = first.patched(DEFAULT, &[(slot(3), Some(U256::MAX)), (slot(4), None)]);
        assert_eq!(next.len(), 9);
        assert_eq!(next.get(&slot(3)), Some(&U256::MAX));
        assert_eq!(next.get(&slot(4)), None);
        assert!(first.same_entries(&SlotMap::from_entries(DEFAULT, map.len(), map.iter())));
    }

    #[test]
    fn shard_count_grows_with_the_account_and_shrinks_with_a_gap() {
        assert_eq!(StorageSharding::default(), DEFAULT);
        assert_eq!(DEFAULT.shards_for(SHARD_THRESHOLD - 1), 1);
        assert_eq!(DEFAULT.shards_for(SHARD_THRESHOLD), SHARDS);
        assert_eq!(DEFAULT.shards_for(SHARDS * SHARD_SLOTS), SHARDS);
        assert_eq!(DEFAULT.shards_for(SHARDS * SHARD_SLOTS + 1), 2 * SHARDS);
        assert_eq!(DEFAULT.shards_for(1_700_000), 16_384);

        assert_eq!(DEFAULT.next_shards(SHARDS, SHARD_THRESHOLD - 1), SHARDS);
        assert_eq!(DEFAULT.next_shards(SHARDS, SHARD_THRESHOLD / 2 - 1), 1);
        assert_eq!(
            DEFAULT.next_shards(2 * SHARDS, SHARDS * SHARD_SLOTS),
            2 * SHARDS
        );
        assert_eq!(
            DEFAULT.next_shards(2 * SHARDS, SHARDS * SHARD_SLOTS / 2),
            SHARDS
        );
    }

    #[test]
    fn growing_past_a_shard_boundary_keeps_content_and_the_old_map() {
        let limit = (SHARDS * SHARD_SLOTS) as u64;
        let map = big_map(limit);
        let first = SlotMap::from_entries(DEFAULT, map.len(), map.iter());
        assert_eq!(first.shard_count(), SHARDS);

        let added: Vec<SlotUpdate> = (limit..limit + 10)
            .map(|i| (slot(i), Some(U256::from(i))))
            .collect();
        let grown_map = big_map(limit + 10);
        let expected = SlotMap::from_entries(DEFAULT, grown_map.len(), grown_map.iter());
        let patched = first.patched(DEFAULT, &added);
        let refreshed =
            SlotMap::refreshed(DEFAULT, Some(&first), grown_map.len(), grown_map.iter());
        [&patched, &refreshed].into_iter().for_each(|grown| {
            assert_eq!(grown.shard_count(), 2 * SHARDS);
            assert!(grown.same_entries(&expected));
        });

        assert!(first.same_entries(&SlotMap::from_entries(DEFAULT, map.len(), map.iter())));
        assert_eq!(first.get(&slot(limit)), None);

        // Back below the boundary the count stays, so untouched shards are shared.
        let removed: Vec<SlotUpdate> = added.iter().map(|(slot, _)| (*slot, None)).collect();
        let shrunk = patched.patched(DEFAULT, &removed);
        assert!(shrunk.same_entries(&first));
        assert!(patched.shared_shards(&shrunk) >= 2 * SHARDS - 10);
    }

    #[test]
    fn disabled_never_shards() {
        let sharding = StorageSharding::Disabled;
        assert_eq!(sharding.shards_for(usize::MAX), 1);

        // A map sharded under another configuration goes flat on its next change.
        let map = big_map(20_000);
        let sharded = SlotMap::from_entries(DEFAULT, map.len(), map.iter());
        let flat = sharded.patched(sharding, &[(slot(7), None)]);
        assert!(matches!(flat, SlotMap::Flat(_)));
        assert_eq!(flat.len(), map.len() - 1);
        assert_eq!(flat.get(&slot(8)), Some(&U256::from(8)));
    }

    #[test]
    fn fixed_keeps_its_shard_count_above_the_threshold() {
        let sharding = StorageSharding::Fixed {
            threshold: 100,
            shards: 5,
        };
        let map = big_map(99);
        let flat = SlotMap::from_entries(sharding, map.len(), map.iter());
        assert_eq!(flat.shard_count(), 1);

        let added: Vec<SlotUpdate> = (99..5_000)
            .map(|i| (slot(i), Some(U256::from(i))))
            .collect();
        let grown = flat.patched(sharding, &added);
        assert_eq!(grown.shard_count(), 8);
        assert_eq!(sharding.shards_for(1_700_000), 8);

        let expected = big_map(5_000);
        assert!(grown.same_entries(&SlotMap::from_entries(
            DEFAULT,
            expected.len(),
            expected.iter()
        )));
    }

    #[test]
    fn growing_follows_its_own_limits() {
        let sharding = StorageSharding::Growing {
            threshold: 10,
            min_shards: 3,
            max_slots_per_shard: 4,
        };
        let counts = [9, 10, 16, 17, 1_000].map(|len| sharding.shards_for(len));
        assert_eq!(counts, [1, 4, 4, 8, 256]);

        let map = big_map(1_000);
        let built = SlotMap::from_entries(sharding, map.len(), map.iter());
        assert_eq!(built.shard_count(), 256);
        assert!(
            map.iter()
                .all(|(slot, value)| built.get(slot) == Some(value))
        );
    }

    #[test]
    fn extreme_values_are_normalized() {
        let fixed = |threshold, shards| StorageSharding::Fixed { threshold, shards };
        let growing = |min_shards, max_slots_per_shard| StorageSharding::Growing {
            threshold: 0,
            min_shards,
            max_slots_per_shard,
        };
        let cases = [
            (fixed(0, 0), 2),
            (fixed(0, 1), 2),
            (fixed(0, 1_000), 1_024),
            (fixed(0, usize::MAX), MAX_SHARDS),
            (growing(0, usize::MAX), 2),
            (growing(1, 100), 2),
            (growing(0, 0), 128),
        ];
        cases.into_iter().for_each(|(sharding, shards)| {
            assert_eq!(sharding.shards_for(100), shards, "{sharding:?}");
            assert_eq!(sharding.shards_for(0), 1, "{sharding:?}");
        });
        assert_eq!(growing(0, 0).next_shards(2, usize::MAX), MAX_SHARDS);

        // From empty to filled and back under the smallest limits.
        let updates: Vec<SlotUpdate> = big_map(100)
            .into_iter()
            .map(|(k, v)| (k, Some(v)))
            .collect();
        let removals: Vec<SlotUpdate> = updates.iter().map(|(slot, _)| (*slot, None)).collect();
        [fixed(0, 0), growing(0, 0)]
            .into_iter()
            .for_each(|sharding| {
                let empty = SlotMap::from_entries(sharding, 0, std::iter::empty());
                let filled = empty.patched(sharding, &updates);
                assert_eq!(filled.len(), 100);
                assert_eq!(filled.patched(sharding, &removals).len(), 0);
            });
    }
}
