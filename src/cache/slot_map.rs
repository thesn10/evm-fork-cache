//! Per-account storage maps shared between snapshots.
//!
//! Small accounts keep one flat `Arc<HashMap>`. An account above
//! [`SHARD_THRESHOLD`] slots (a singleton such as the Uniswap V4 `PoolManager`)
//! is split into [`SHARDS`] independently shared maps keyed by the low bits of
//! the slot, so a snapshot that changes a few slots copies only the shards they
//! fall into instead of the whole account.

use std::collections::HashMap;
use std::sync::Arc;

use alloy_primitives::U256;

const SHARDS: usize = 1024;
const SHARD_THRESHOLD: usize = 8192;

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

fn shard_of(slot: &U256) -> usize {
    slot.as_limbs()[0] as usize & (SHARDS - 1)
}

impl SlotMap {
    pub(crate) fn get(&self, slot: &U256) -> Option<&U256> {
        match self {
            SlotMap::Flat(map) => map.get(slot),
            SlotMap::Sharded(sharded) => sharded.shards[shard_of(slot)].get(slot),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            SlotMap::Flat(map) => map.len(),
            SlotMap::Sharded(sharded) => sharded.len,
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
        if len < SHARD_THRESHOLD {
            return SlotMap::Flat(Arc::new(entries.map(|(k, v)| (*k, *v)).collect()));
        }

        let mut shards: Vec<HashMap<U256, U256>> = (0..SHARDS)
            .map(|_| HashMap::with_capacity(len / SHARDS + 1))
            .collect();
        entries.for_each(|(k, v)| {
            shards[shard_of(k)].insert(*k, *v);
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
        match prev {
            Some(SlotMap::Flat(prev_map)) if len < SHARD_THRESHOLD => {
                let unchanged = prev_map.len() == len
                    && entries
                        .clone()
                        .all(|(slot, value)| prev_map.get(slot) == Some(value));
                if unchanged {
                    SlotMap::Flat(Arc::clone(prev_map))
                } else {
                    SlotMap::from_entries(len, entries)
                }
            }
            Some(SlotMap::Sharded(prev_sharded)) if len >= SHARD_THRESHOLD => {
                Self::refresh_sharded(prev_sharded, len, entries)
            }
            _ => SlotMap::from_entries(len, entries),
        }
    }

    fn refresh_sharded<'a, I>(prev: &Arc<Sharded>, len: usize, entries: I) -> SlotMap
    where
        I: Iterator<Item = (&'a U256, &'a U256)> + Clone,
    {
        let mut counts = vec![0usize; SHARDS];
        let mut changed = vec![false; SHARDS];
        entries.clone().for_each(|(slot, value)| {
            let shard = shard_of(slot);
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
            if let Some(shard) = &mut rebuilt[shard_of(slot)] {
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

    /// `self` with `updates` applied, copying only the shards they touch.
    /// `None` for a flat map, which the caller rebuilds with [`refreshed`](Self::refreshed).
    pub(crate) fn patched(&self, updates: &[SlotUpdate]) -> Option<SlotMap> {
        let SlotMap::Sharded(prev) = self else {
            return None;
        };

        let mut shards = prev.shards.clone();
        let mut len = prev.len;
        let mut touched: HashMap<usize, HashMap<U256, U256>> = HashMap::new();
        for (slot, value) in updates {
            let index = shard_of(slot);
            let shard = touched
                .entry(index)
                .or_insert_with(|| (*prev.shards[index]).clone());
            len = match (shard.get(slot).is_some(), value) {
                (false, Some(_)) => len + 1,
                (true, None) => len - 1,
                _ => len,
            };
            match value {
                Some(value) => shard.insert(*slot, *value),
                None => shard.remove(slot),
            };
        }
        touched
            .into_iter()
            .for_each(|(index, shard)| shards[index] = Arc::new(shard));

        (len >= SHARD_THRESHOLD).then(|| SlotMap::Sharded(Arc::new(Sharded { shards, len })))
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
        let patched = first.patched(&updates).expect("sharded");

        let mut edited = map.clone();
        edited.insert(slot(7), U256::MAX);
        edited.remove(&slot(9));
        edited.insert(slot(50_000), U256::from(1));
        let refreshed = SlotMap::from_entries(edited.len(), edited.iter());

        assert!(patched.same_entries(&refreshed));
        assert!(first.shared_shards(&patched) >= SHARDS - 4);
    }
}
