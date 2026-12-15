//! Bounded one-way endpoint used by the AIOS guest self-test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error { Denied, Full, Closed }

pub struct Channel<const N: usize> {
    sender: usize, receiver: usize, head: usize, len: usize, closed: bool, data: [u64;N],
}
impl<const N: usize> Channel<N> {
    pub const fn new(sender: usize, receiver: usize) -> Self {
        Self { sender, receiver, head: 0, len: 0, closed: false, data: [0;N] }
    }
    pub fn send(&mut self, caller: usize, target: usize, message: u64) -> Result<(), Error> {
        if caller != self.sender || target != self.receiver { return Err(Error::Denied); }
        if self.closed { return Err(Error::Closed); }
        if self.len == N { return Err(Error::Full); }
        self.data[(self.head+self.len)%N]=message;
        self.len+=1;
        Ok(())
    }
    pub fn recv(&mut self, caller: usize) -> Result<Option<u64>,Error> {
        if caller != self.receiver { return Err(Error::Denied); }
        if self.closed { return Err(Error::Closed); }
        if self.len == 0 { return Ok(None); }
        let value=self.data[self.head];
        self.data[self.head]=0;
        self.head=(self.head+1)%N;
        self.len-=1;
        Ok(Some(value))
    }
    pub fn close(&mut self, task: usize) {
        if task == self.receiver {
            self.closed=true;
            self.data=[0;N];
            self.head=0; self.len=0;
        }
    }
}
