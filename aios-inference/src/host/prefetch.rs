//! Bounded, ordered read-ahead for cold matrix blocks.
//! - Generic `Read + Seek` path keeps single-cursor compatibility for tests.
//! - Windows `File` path uses a 4-thread parallel NVMe `seek_read` pool with
//!   strictly bounded in-flight buffers to saturate PCIe NVMe queue depth.
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io;
#[cfg(test)]
use std::io::{Read, Seek, SeekFrom};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
#[cfg(test)]
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Span = (u64, usize);
type Block = io::Result<(u64, Vec<u8>)>;

struct ParallelState {
    jobs: VecDeque<(u64, u64, usize)>,
    ready: BTreeMap<u64, Block>,
    buffers: Vec<Vec<u8>>,
    in_flight: usize,
    max_inflight: usize,
    closed: bool,
}

struct ParallelShared {
    lock: Mutex<ParallelState>,
    job_cv: Condvar,
    ready_cv: Condvar,
}

fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF on weight read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

enum Backend {
    #[cfg(test)]
    Serial {
        plans: Option<SyncSender<Vec<Span>>>,
        blocks: Option<Receiver<Block>>,
        recycle: SyncSender<Vec<u8>>,
        worker: Option<JoinHandle<()>>,
    },
    Parallel {
        shared: Arc<ParallelShared>,
        workers: Vec<JoinHandle<()>>,
        next_submit: u64,
        next_consume: u64,
    },
}

pub struct Pipeline {
    backend: Backend,
    remaining: usize,
    count: usize,
    pub ready_reads: usize,
    wait: Duration,
    depth: usize,
}

impl Pipeline {
    #[cfg(test)]
    pub fn new(mut reader: impl Read + Seek + Send + 'static, depth: usize) -> Self {
        assert!((1..=4).contains(&depth));
        let (plans, jobs) = sync_channel::<Vec<Span>>(1);
        let (ready, blocks) = sync_channel(depth - 1);
        let (recycle, buffers) = sync_channel::<Vec<u8>>(depth + 1);
        let worker = thread::Builder::new()
            .name("weight-read".into())
            .spawn(move || {
                for plan in jobs {
                    for (addr, n) in plan {
                        let mut data = buffers.try_recv().unwrap_or_default();
                        data.resize(n, 0);
                        let result = reader
                            .seek(SeekFrom::Start(addr))
                            .and_then(|_| reader.read_exact(&mut data))
                            .map(|_| (addr, data));
                        let failed = result.is_err();
                        if ready.send(result).is_err() || failed {
                            return;
                        }
                    }
                }
            })
            .expect("weight reader thread");
        Self {
            backend: Backend::Serial {
                plans: Some(plans),
                blocks: Some(blocks),
                recycle,
                worker: Some(worker),
            },
            remaining: 0,
            count: 0,
            ready_reads: 0,
            wait: Duration::ZERO,
            depth,
        }
    }

    /// Multi-queue parallel NVMe prefetcher: opens an independent `File` handle per worker
    /// so Windows kernel `FILE_OBJECT` locks never serialize concurrent `seek_read` calls!
    pub fn new_file(path: Option<&Path>, fallback: File, depth: usize) -> Self {
        assert!((1..=4).contains(&depth));
        let num_workers = 8usize;
        let max_inflight = (depth * 3).max(8);
        let fallback = Arc::new(fallback);
        let shared = Arc::new(ParallelShared {
            lock: Mutex::new(ParallelState {
                jobs: VecDeque::new(),
                ready: BTreeMap::new(),
                buffers: Vec::with_capacity(max_inflight + 2),
                in_flight: 0,
                max_inflight,
                closed: false,
            }),
            job_cv: Condvar::new(),
            ready_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(num_workers);
        for id in 0..num_workers {
            let s = Arc::clone(&shared);
            let f = path
                .and_then(|p| {
                    File::options()
                        .read(true)
                        .share_mode(1)
                        .custom_flags(0x0800_0000)
                        .open(p)
                        .ok()
                        .map(Arc::new)
                })
                .unwrap_or_else(|| Arc::clone(&fallback));
            let h = thread::Builder::new()
                .name(format!("nvme-read-{id}"))
                .spawn(move || {
                    loop {
                        let (seq, addr, n, mut data) = {
                            let mut st = s.lock.lock().unwrap();
                            loop {
                                if st.closed {
                                    return;
                                }
                                if st.in_flight < st.max_inflight {
                                    if let Some((seq, addr, n)) = st.jobs.pop_front() {
                                        st.in_flight += 1;
                                        let buf = st.buffers.pop().unwrap_or_default();
                                        break (seq, addr, n, buf);
                                    }
                                }
                                st = s.job_cv.wait(st).unwrap();
                            }
                        };
                        data.resize(n, 0);
                        let res = read_exact_at(&f, addr, &mut data).map(|()| (addr, data));
                        let mut st = s.lock.lock().unwrap();
                        st.ready.insert(seq, res);
                        s.ready_cv.notify_one();
                    }
                })
                .expect("nvme reader thread");
            workers.push(h);
        }
        Self {
            backend: Backend::Parallel {
                shared,
                workers,
                next_submit: 0,
                next_consume: 0,
            },
            remaining: 0,
            count: 0,
            ready_reads: 0,
            wait: Duration::ZERO,
            depth,
        }
    }

    pub fn plan(&mut self, spans: Vec<Span>) {
        assert_eq!(self.remaining, 0, "unconsumed weight spans");
        if spans.is_empty() {
            return;
        }
        self.remaining = spans.len();
        match &mut self.backend {
            #[cfg(test)]
            Backend::Serial { plans, .. } => {
                plans
                    .as_ref()
                    .unwrap()
                    .send(spans)
                    .expect("weight reader exited");
            }
            Backend::Parallel {
                shared,
                next_submit,
                ..
            } => {
                let mut st = shared.lock.lock().unwrap();
                for (addr, n) in spans {
                    st.jobs.push_back((*next_submit, addr, n));
                    *next_submit += 1;
                }
                shared.job_cv.notify_all();
            }
        }
    }

    pub fn next(&mut self, addr: u64, n: usize) -> io::Result<Vec<u8>> {
        assert_ne!(self.remaining, 0, "missing prefetch plan");
        let start = Instant::now();
        let (offset, bytes) = match &mut self.backend {
            #[cfg(test)]
            Backend::Serial { blocks, .. } => {
                let rx = blocks.as_ref().unwrap();
                match rx.try_recv() {
                    Ok(result) => {
                        self.ready_reads += 1;
                        result?
                    }
                    Err(_) => rx
                        .recv()
                        .map_err(|_| io::Error::other("weight reader exited"))??,
                }
            }
            Backend::Parallel {
                shared,
                next_consume,
                ..
            } => {
                let seq = *next_consume;
                *next_consume += 1;
                let mut st = shared.lock.lock().unwrap();
                let res = if let Some(r) = st.ready.remove(&seq) {
                    self.ready_reads += 1;
                    r
                } else {
                    loop {
                        if let Some(r) = st.ready.remove(&seq) {
                            break r;
                        }
                        st = shared.ready_cv.wait(st).unwrap();
                    }
                };
                st.in_flight = st.in_flight.saturating_sub(1);
                shared.job_cv.notify_all();
                res?
            }
        };
        self.wait += start.elapsed();
        self.remaining -= 1;
        self.count += 1;
        if (addr, n) != (offset, bytes.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong weight block",
            ));
        }
        Ok(bytes)
    }

    pub fn recycle(&self, bytes: Vec<u8>) {
        match &self.backend {
            #[cfg(test)]
            Backend::Serial { recycle, .. } => {
                let _ = recycle.try_send(bytes);
            }
            Backend::Parallel { shared, .. } => {
                let mut st = shared.lock.lock().unwrap();
                if st.buffers.len() < st.max_inflight + 2 {
                    st.buffers.push(bytes);
                }
            }
        }
    }

    pub fn report(&self) {
        eprintln!(
            "prefetch={} blocks={} wait_ms={}",
            self.depth,
            self.count,
            self.wait.as_millis()
        );
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        match &mut self.backend {
            #[cfg(test)]
            Backend::Serial {
                plans,
                blocks,
                worker,
                ..
            } => {
                plans.take();
                blocks.take();
                if let Some(handle) = worker.take() {
                    let _ = handle.join();
                }
            }
            Backend::Parallel {
                shared, workers, ..
            } => {
                {
                    let mut st = shared.lock.lock().unwrap();
                    st.closed = true;
                    shared.job_cv.notify_all();
                }
                for h in workers.drain(..) {
                    let _ = h.join();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn offset_order_and_partial_last_block() {
        let mut q = Pipeline::new(Cursor::new(vec![1, 2, 3, 4, 5]), 1);
        q.plan(vec![(2, 3), (0, 2)]);
        let b = q.next(2, 3).unwrap();
        assert_eq!(b, [3, 4, 5]);
        q.recycle(b);
        assert_eq!(q.next(0, 2).unwrap(), [1, 2]);
        q.plan(vec![(4, 2)]);
        assert_eq!(
            q.next(4, 2).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
    #[test]
    fn mismatch_rejected_and_shutdown_unblocks_producer() {
        let mut q = Pipeline::new(Cursor::new(vec![1, 2, 3]), 1);
        q.plan(vec![(0, 1); 10]);
        assert!(q.next(1, 1).is_err());
    }
}
