fn snapshot(&mut self, x: &[f32], heads: &[usize]) {
    if !crate::look::enabled() {
        return;
    }
    assert!(matches!(self.policy, Policy::Cpu));
    self.saved.resize(64 * 2560, 0.);
    self.valid_rows = 0;
    for &i in heads {
        assert!(i < 64);
        self.saved[i * 2560..][..2560].copy_from_slice(&x[i * 2560..][..2560]);
        self.valid_rows |= 1u64 << i;
    }
}
fn hidden_row(&self, row: usize, out: &mut [f32; 2560]) {
    if matches!(self.policy, Policy::Cpu) {
        assert!(row < 64 && self.valid_rows & (1u64 << row) != 0);
        out.copy_from_slice(&self.saved[row * 2560..][..2560]);
    } else {
        self.resident
            .as_ref()
            .unwrap()
            .copy_hidden(self.device.as_ref().unwrap(), row, out)
            .unwrap()
    }
}
