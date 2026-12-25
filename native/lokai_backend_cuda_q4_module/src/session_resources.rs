use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

/// The registry locates resources; model sessions, not this index, own them.
pub(crate) struct SessionResources<T> {
    entries: HashMap<u64, Weak<Mutex<T>>>,
}

impl<T> Default for SessionResources<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<T> SessionResources<T> {
    pub(crate) fn acquire(&mut self, key: u64, create: impl FnOnce() -> T) -> Arc<Mutex<T>> {
        if let Some(owner) = self.get(key) {
            return owner;
        }
        self.entries.retain(|_, owner| owner.strong_count() != 0);
        let owner = Arc::new(Mutex::new(create()));
        self.entries.insert(key, Arc::downgrade(&owner));
        owner
    }

    pub(crate) fn get(&self, key: u64) -> Option<Arc<Mutex<T>>> {
        self.entries.get(&key).and_then(Weak::upgrade)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Resource(Arc<AtomicUsize>);
    impl Drop for Resource {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn resources_retire_after_last_session_owner_not_registry_drop() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut registry = SessionResources::default();
        let first = registry.acquire(7, || Resource(drops.clone()));
        let second = registry.acquire(7, || panic!("live stream must share resources"));
        assert!(Arc::ptr_eq(&first, &second));
        drop(first);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(second);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(registry.get(7).is_none());
    }

    #[test]
    fn reused_stream_address_gets_new_resources_and_prunes_dead_entries() {
        let mut registry = SessionResources::default();
        let old = registry.acquire(7, || 42);
        drop(old);
        let new = registry.acquire(7, || 99);
        assert_eq!(*new.lock().unwrap(), 99);
        drop(new);
        let _live = registry.acquire(8, || 100);
        assert_eq!(registry.entries.len(), 1);
        assert!(registry.get(7).is_none());
    }
}
