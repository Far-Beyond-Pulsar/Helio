//! The queue the graph's finish threads take their work from.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A first-in, first-out queue that wakes one waiting thread per item.
///
/// `std`'s channel has one receiver, so sharing it takes a lock its waiting
/// receiver holds: the other threads queue on that lock, and each item wakes
/// one thread that then wakes the next. A frame hands its pieces over a tenth
/// of a millisecond apart, so that chain started pieces late while threads
/// sat idle. It also lets the thread that waits for the results take work
/// itself ([`Self::try_take`]).
pub(crate) struct WorkQueue<T> {
    state: Mutex<State<T>>,
    /// Signalled once per item, and for all when the queue closes.
    ready: Condvar,
}

struct State<T> {
    items: VecDeque<T>,
    closed: bool,
}

impl<T> WorkQueue<T> {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                items: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
        }
    }

    /// No caller's code runs under the lock, so a panic leaves nothing half
    /// done behind it.
    fn state(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn push(&self, item: T) {
        self.state().items.push_back(item);
        self.ready.notify_one();
    }

    /// The oldest item, waited for. `None` once the queue is closed and empty.
    pub(crate) fn take(&self) -> Option<T> {
        let mut state = self
            .ready
            .wait_while(self.state(), |s| s.items.is_empty() && !s.closed)
            .unwrap_or_else(PoisonError::into_inner);
        state.items.pop_front()
    }

    /// The oldest item `wanted` accepts, if one waits.
    pub(crate) fn try_take(&self, wanted: impl Fn(&T) -> bool) -> Option<T> {
        let mut state = self.state();
        let at = state.items.iter().position(wanted)?;
        state.items.remove(at)
    }

    /// No more items come: threads waiting in [`Self::take`] leave once what
    /// is queued is taken.
    pub(crate) fn close(&self) {
        self.state().closed = true;
        self.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    /// Every waiting thread is woken by an item of its own: all of them hold
    /// one at the same time, which one thread waking the next after it is done
    /// would never reach.
    #[test]
    fn as_many_threads_work_as_items_wait() {
        const THREADS: usize = 4;
        let queue = WorkQueue::new();
        let together = Barrier::new(THREADS);
        let mut taken: Vec<usize> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let item = queue.take().expect("the queue is open");
                        together.wait();
                        item
                    })
                })
                .collect();
            (0..THREADS).for_each(|i| queue.push(i));
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        taken.sort_unstable();
        assert_eq!(taken, [0, 1, 2, 3]);
    }

    #[test]
    fn a_closed_queue_gives_what_it_holds_and_then_nothing() {
        let queue = WorkQueue::new();
        queue.push(1);
        queue.push(2);
        queue.push(3);
        assert_eq!(queue.try_take(|&i| i > 1), Some(2));
        assert_eq!(queue.try_take(|&i| i > 3), None);
        queue.close();
        let left = [queue.take(), queue.take(), queue.take()];
        assert_eq!(left, [Some(1), Some(3), None]);
    }
}
