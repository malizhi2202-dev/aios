//! Kernel-side package syscalls with task identity supplied by the dispatcher.

use crate::{
    package_catalog::PackageCatalog,
    package_format::MAX_PACKAGE_BYTES,
    package_signature::TrustStore,
    package_store::{AppId, InstallToken, PackageInstallPolicy, PackageStore, StoreError, TaskIdentity, MAX_INSTALL_CHUNK},
};
use crate::block::BlockWrite;

pub const SYSCALL_PACKAGE_BEGIN: u64 = 23;
pub const SYSCALL_PACKAGE_WRITE: u64 = 24;
pub const SYSCALL_PACKAGE_COMMIT: u64 = 25;
pub const SYSCALL_PACKAGE_ABORT: u64 = 26;
pub const SYSCALL_PACKAGE_UNINSTALL: u64 = 27;
pub const SYSCALL_PACKAGE_ENUMERATE: u64 = 28;
pub const SYSCALL_PACKAGE_SOURCE_LEN: u64 = 29;
pub const SYSCALL_PACKAGE_SOURCE_READ: u64 = 30;

const APP_ID_MAX: usize = 32;
const LIST_HEADER_BYTES: usize = 16;
const LIST_ENTRY_BYTES: usize = 48;
const MAX_LIST_BYTES: usize = LIST_HEADER_BYTES + LIST_ENTRY_BYTES * 2;

pub trait UserMemory {
    fn read_user(&mut self, address: u64, destination: &mut [u8]) -> bool;
    fn write_user(&mut self, address: u64, source: &[u8]) -> bool;
}

pub struct PackageService<'store, 'source, 'trust, D, P> {
    store: PackageStore<'store, D>,
    installer: TaskIdentity,
    source: PackageCatalog<'source>,
    verifier: TrustStore<'trust>,
    policy: P,
    pending: Option<(u64, InstallToken)>,
    next_user_token: u64,
    last_commit_error: Option<StoreError>,
}

impl<'store, 'source, 'trust, D: BlockWrite, P: PackageInstallPolicy> PackageService<'store, 'source, 'trust, D, P> {
    pub fn new(
        store: PackageStore<'store, D>,
        installer: TaskIdentity,
        source: PackageCatalog<'source>,
        verifier: TrustStore<'trust>,
        policy: P,
    ) -> Self {
        let trusted_installer = store.trusted_installer_identity();
        let installer = if installer == trusted_installer { trusted_installer } else { 0 };
        Self { store, installer, source, verifier, policy, pending: None, next_user_token: 1, last_commit_error: None }
    }

    pub fn last_commit_error(&self) -> Option<StoreError> { self.last_commit_error }

    pub fn dispatch(&mut self, caller: TaskIdentity, syscall: u64, args: [u64; 4], memory: &mut impl UserMemory) -> i64 {
        if caller == 0 || caller != self.installer {
            return -1;
        }
        match syscall {
            SYSCALL_PACKAGE_BEGIN => self.begin(args[0], args[1], memory),
            SYSCALL_PACKAGE_WRITE => self.write(args, memory),
            SYSCALL_PACKAGE_COMMIT => self.commit(args[0]),
            SYSCALL_PACKAGE_ABORT => self.abort(args[0]),
            SYSCALL_PACKAGE_UNINSTALL => self.uninstall(args[0], memory),
            SYSCALL_PACKAGE_ENUMERATE => self.enumerate(args[0], args[1], memory),
            SYSCALL_PACKAGE_SOURCE_LEN => self.source_len(args[0]),
            SYSCALL_PACKAGE_SOURCE_READ => self.source_read(args, memory),
            _ => -38,
        }
    }

    pub fn store_mut(&mut self) -> &mut PackageStore<'store, D> { &mut self.store }

    fn begin(&mut self, app_address: u64, total_len: u64, memory: &mut impl UserMemory) -> i64 {
        let app_id = match read_app_id(memory, app_address) {
            Ok(value) => value,
            Err(code) => return code,
        };
        let Ok(length) = u32::try_from(total_len) else { return -22; };
        let Some((_, package)) = self.source.find_app(app_id.as_str()) else { return -2; };
        if package.len() != length as usize || package.len() > MAX_PACKAGE_BYTES { return -22; }
        let user_token = self.next_user_token;
        let Some(next_user_token) = user_token.checked_add(1) else { return -75; };
        let token = match self.store.begin_install(self.installer, app_id, length) {
            Ok(value) => value,
            Err(error) => return store_errno(error),
        };
        self.next_user_token = next_user_token;
        self.pending = Some((user_token, token));
        user_token as i64
    }

    fn write(&mut self, args: [u64; 4], memory: &mut impl UserMemory) -> i64 {
        let Some((_, token)) = self.pending.filter(|(user_token, _)| *user_token == args[0]) else { return -22; };
        let Ok(offset) = u32::try_from(args[1]) else { return -22; };
        let Ok(length) = usize::try_from(args[3]) else { return -22; };
        if length > MAX_INSTALL_CHUNK { return -7; }
        if length == 0 { return -22; }
        let mut bytes = [0u8; MAX_INSTALL_CHUNK];
        if !memory.read_user(args[2], &mut bytes[..length]) { return -14; }
        match self.store.write_chunk(self.installer, token, offset, &bytes[..length]) {
            Ok(()) => 0,
            Err(error) => store_errno(error),
        }
    }

    fn commit(&mut self, user_token: u64) -> i64 {
        self.last_commit_error = None;
        let Some((_, token)) = self.pending.filter(|(token_id, _)| *token_id == user_token) else { return -22; };
        match self.store.commit_install(self.installer, token, &self.verifier, &self.policy) {
            Ok(generation) => {
                self.pending = None;
                generation.min(i64::MAX as u64) as i64
            }
            Err(error) => {
                self.last_commit_error = Some(error);
                store_errno(error)
            }
        }
    }

    fn abort(&mut self, user_token: u64) -> i64 {
        let Some((_, token)) = self.pending.filter(|(token_id, _)| *token_id == user_token) else { return -22; };
        match self.store.abort_install(self.installer, token) {
            Ok(()) => { self.pending = None; 0 }
            Err(error) => store_errno(error),
        }
    }

    fn uninstall(&mut self, app_address: u64, memory: &mut impl UserMemory) -> i64 {
        let app_id = match read_app_id(memory, app_address) {
            Ok(value) => value,
            Err(code) => return code,
        };
        self.store.uninstall(self.installer, app_id).map(|_| 0).unwrap_or_else(store_errno)
    }

    fn enumerate(&mut self, address: u64, capacity: u64, memory: &mut impl UserMemory) -> i64 {
        let Ok(capacity) = usize::try_from(capacity) else { return -22; };
        let installed = match self.store.list_installed(self.installer) {
            Ok(value) => value,
            Err(error) => return store_errno(error),
        };
        let needed = LIST_HEADER_BYTES + installed.len() * LIST_ENTRY_BYTES;
        if capacity < needed { return -28; }
        let mut output = [0u8; MAX_LIST_BYTES];
        output[..8].copy_from_slice(&installed.generation().to_le_bytes());
        output[8..12].copy_from_slice(&(installed.len() as u32).to_le_bytes());
        output[12..16].copy_from_slice(&(LIST_ENTRY_BYTES as u32).to_le_bytes());
        for (index, package) in installed.iter().enumerate() {
            let start = LIST_HEADER_BYTES + index * LIST_ENTRY_BYTES;
            let entry = &mut output[start..start + LIST_ENTRY_BYTES];
            let id = package.app_id.as_str().as_bytes();
            entry[..id.len()].copy_from_slice(id);
            let version = start + 32;
            for (component, value) in package.version.iter().enumerate() {
                output[version + component * 2..version + component * 2 + 2].copy_from_slice(&value.to_le_bytes());
            }
            output[version + 6..version + 10].copy_from_slice(&package.length.to_le_bytes());
            output[version + 10..version + 12].copy_from_slice(&package.sectors.to_le_bytes());
        }
        if !memory.write_user(address, &output[..needed]) { return -14; }
        installed.len() as i64
    }

    fn source_len(&self, index: u64) -> i64 {
        let Ok(index) = usize::try_from(index) else { return -2; };
        let Some(package) = self.source.get(index) else { return -2; };
        package.len() as i64
    }

    fn source_read(&self, args: [u64; 4], memory: &mut impl UserMemory) -> i64 {
        let Ok(index) = usize::try_from(args[0]) else { return -2; };
        let Ok(offset) = usize::try_from(args[1]) else { return -22; };
        let Ok(length) = usize::try_from(args[3]) else { return -22; };
        if length == 0 { return -22; }
        if length > MAX_INSTALL_CHUNK { return -7; }
        let Some(package) = self.source.get(index) else { return -2; };
        let Some(end) = offset.checked_add(length) else { return -22; };
        let Some(bytes) = package.get(offset..end) else { return -22; };
        if !memory.write_user(args[2], bytes) { return -14; }
        length as i64
    }
}

fn read_app_id(memory: &mut impl UserMemory, address: u64) -> Result<AppId, i64> {
    let mut bytes = [0u8; APP_ID_MAX + 1];
    let mut length = None;
    for index in 0..bytes.len() {
        let Some(at) = address.checked_add(index as u64) else { return Err(-14); };
        if !memory.read_user(at, &mut bytes[index..index + 1]) { return Err(-14); }
        if bytes[index] == 0 { length = Some(index); break; }
    }
    let Some(length) = length.filter(|length| *length > 0) else { return Err(-22); };
    let Ok(text) = core::str::from_utf8(&bytes[..length]) else { return Err(-22); };
    AppId::parse(text).map_err(|_| -22)
}

fn store_errno(error: StoreError) -> i64 {
    match error {
        StoreError::Denied => -1,
        StoreError::NotFound => -2,
        StoreError::ChunkTooLarge => -7,
        StoreError::PolicyDenied | StoreError::Signature(_) | StoreError::InvalidPackage(_) | StoreError::InvalidElf => -13,
        StoreError::Busy => -16,
        StoreError::NoSpace | StoreError::TooManyPackages => -28,
        StoreError::SequenceExhausted => -75,
        StoreError::InvalidAppId | StoreError::InvalidLength | StoreError::OutOfOrder | StoreError::Incomplete
        | StoreError::AppIdMismatch | StoreError::BadToken => -22,
        StoreError::Io(_) | StoreError::Uncertain(_) | StoreError::NeedsReset | StoreError::Corrupt
        | StoreError::Layout => -5,
    }
}
