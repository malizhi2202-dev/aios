//! Bounded, generation-bound capability discovery and revocation.

use crate::block::BlockWrite;
use crate::package_format::{CapabilityView, MAX_CAPABILITIES, MAX_PERMISSIONS_PER_CAPABILITY};
use crate::package_policy::{PolicyError, RegistryPolicy};
use crate::package_signature::{SignatureError, TrustStore};
use crate::package_store::{AppId, PackageStore, StoreError, TaskIdentity};
use crate::task_workspace::{TaskDirectory, WorkspaceId};

const MAX_REGISTRY_ENTRIES: usize = 2 * MAX_CAPABILITIES;
pub const MAX_WORKSPACE_GRANTS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryError {
    Store(StoreError),
    Signature(SignatureError),
    InvalidIdentity,
    CorruptPackage,
    InvalidElf,
    IncompatibleAbi,
    UnsupportedSchema,
    PolicyDenied,
    DuplicateApp,
    DuplicateCapability,
    Capacity,
    NotFound,
    CallerDenied,
    WorkspaceDenied,
    TaskAlreadyBound,
    StaleGeneration,
    SchemaMismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Name {
    bytes: [u8; 32],
    len: u8,
}

const EMPTY_NAME: Name = Name { bytes: [0; 32], len: 0 };

impl Name {
    fn parse(value: &str) -> Result<Self, RegistryError> {
        let input = value.as_bytes();
        if input.is_empty() || input.len() > 32 {
            return Err(RegistryError::CorruptPackage);
        }
        let mut bytes = [0; 32];
        bytes[..input.len()].copy_from_slice(input);
        Ok(Self { bytes, len: input.len() as u8 })
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).expect("package IDs are validated")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CapabilityEntry {
    app_id: AppId,
    app_version: [u16; 3],
    capability_id: Name,
    input_schema: Name,
    input_schema_version: u16,
    output_schema: Name,
    output_schema_version: u16,
    permissions: [Name; MAX_PERMISSIONS_PER_CAPABILITY],
    permission_count: usize,
    side_effect_flags: u16,
    generation: u64,
    task: Option<TaskIdentity>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkspaceGrant {
    app_id: AppId,
    workspace: WorkspaceId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilityHandle {
    app_id: AppId,
    app_version: [u16; 3],
    capability_id: Name,
    input_schema: Name,
    input_schema_version: u16,
    output_schema: Name,
    output_schema_version: u16,
    permissions: [Name; MAX_PERMISSIONS_PER_CAPABILITY],
    permission_count: usize,
    side_effect_flags: u16,
    generation: u64,
}

impl CapabilityHandle {
    pub fn app_id(&self) -> &str { self.app_id.as_str() }
    pub fn app_version(&self) -> [u16; 3] { self.app_version }
    pub fn capability_id(&self) -> &str { self.capability_id.as_str() }
    pub fn input_schema(&self) -> &str { self.input_schema.as_str() }
    pub fn input_schema_version(&self) -> u16 { self.input_schema_version }
    pub fn output_schema(&self) -> &str { self.output_schema.as_str() }
    pub fn output_schema_version(&self) -> u16 { self.output_schema_version }
    pub fn permissions(&self) -> impl Iterator<Item = &str> {
        self.permissions[..self.permission_count].iter().map(Name::as_str)
    }
    pub fn side_effect_flags(&self) -> u16 { self.side_effect_flags }
    pub fn generation(&self) -> u64 { self.generation }
}

pub struct CapabilityRegistry {
    generation: u64,
    entries: [Option<CapabilityEntry>; MAX_REGISTRY_ENTRIES],
    count: usize,
    workspace_grants: [Option<WorkspaceGrant>; MAX_WORKSPACE_GRANTS],
    workspace_grant_count: usize,
}

impl CapabilityRegistry {
    pub fn discover<D: BlockWrite, P: RegistryPolicy>(
        store: &mut PackageStore<'_, D>,
        verifier: &TrustStore<'_>,
        policy: &P,
    ) -> Result<Self, RegistryError> {
        let caller = store.trusted_installer_identity();
        let installed = store.list_installed(caller).map_err(RegistryError::Store)?;
        let mut registry = Self {
            generation: installed.generation(),
            entries: [None; MAX_REGISTRY_ENTRIES],
            count: 0,
            workspace_grants: [None; MAX_WORKSPACE_GRANTS],
            workspace_grant_count: 0,
        };
        for metadata in installed.iter() {
            if registry.entries[..registry.count]
                .iter()
                .flatten()
                .any(|entry| entry.app_id == metadata.app_id)
            {
                return Err(RegistryError::DuplicateApp);
            }
            let package = store.open_installed(caller, metadata.app_id).map_err(RegistryError::Store)?;
            if package.app_id != metadata.app_id.as_str() || package.app_version != metadata.version {
                return Err(RegistryError::CorruptPackage);
            }
            verifier.verify(&package).map_err(RegistryError::Signature)?;
            crate::elf::Image::parse(package.elf).map_err(|_| RegistryError::InvalidElf)?;
            if policy.supported_abi() == 0
                || package.abi_min > policy.supported_abi()
                || package.abi_max < policy.supported_abi()
            {
                return Err(RegistryError::IncompatibleAbi);
            }
            for capability in package.capabilities() {
                if !policy.schema_supported(capability.input_schema, capability.input_schema_version)
                    || !policy.schema_supported(capability.output_schema, capability.output_schema_version)
                {
                    return Err(RegistryError::UnsupportedSchema);
                }
                match policy.authorize_capability(package.app_id, &capability) {
                    Ok(()) => {}
                    Err(PolicyError::UnsupportedAbi) => return Err(RegistryError::IncompatibleAbi),
                    Err(PolicyError::UnsupportedSchema) => return Err(RegistryError::UnsupportedSchema),
                    Err(_) => return Err(RegistryError::PolicyDenied),
                }
                if registry.entries[..registry.count]
                    .iter()
                    .flatten()
                    .any(|entry| entry.capability_id.as_str() == capability.id)
                {
                    return Err(RegistryError::DuplicateCapability);
                }
                if registry.count == MAX_REGISTRY_ENTRIES {
                    return Err(RegistryError::Capacity);
                }
                registry.entries[registry.count] = Some(copy_capability(
                    metadata.app_id,
                    metadata.version,
                    registry.generation,
                    &capability,
                )?);
                registry.count += 1;
            }
        }
        Ok(registry)
    }

    pub fn generation(&self) -> u64 { self.generation }
    pub fn len(&self) -> usize { self.count }
    pub fn is_empty(&self) -> bool { self.count == 0 }

    pub fn bind_app_task(&mut self, app_id: AppId, task: TaskIdentity) -> Result<(), RegistryError> {
        if task == 0 {
            return Err(RegistryError::InvalidIdentity);
        }
        let mut found = false;
        for entry in self.entries[..self.count].iter_mut().flatten() {
            if entry.app_id == app_id {
                found = true;
                if entry.task.is_some_and(|current| current != task) {
                    return Err(RegistryError::TaskAlreadyBound);
                }
            } else if entry.task == Some(task) {
                return Err(RegistryError::TaskAlreadyBound);
            }
        }
        if !found {
            return Err(RegistryError::NotFound);
        }
        for entry in self.entries[..self.count].iter_mut().flatten() {
            if entry.app_id == app_id {
                entry.task = Some(task);
            }
        }
        Ok(())
    }

    /// Grant one installed provider to a supervisor-created workspace. This
    /// does not grant other workspaces and is idempotent for the same pair.
    pub fn bind_app_workspace(
        &mut self,
        app_id: AppId,
        workspace: WorkspaceId,
    ) -> Result<(), RegistryError> {
        if workspace.get() == 0 { return Err(RegistryError::InvalidIdentity); }
        if !self.entries[..self.count].iter().flatten().any(|entry| entry.app_id == app_id) {
            return Err(RegistryError::NotFound);
        }
        if self.workspace_grants[..self.workspace_grant_count].iter().flatten()
            .any(|grant| grant.app_id == app_id && grant.workspace == workspace)
        {
            return Ok(());
        }
        if self.workspace_grant_count == MAX_WORKSPACE_GRANTS {
            return Err(RegistryError::Capacity);
        }
        self.workspace_grants[self.workspace_grant_count] = Some(WorkspaceGrant { app_id, workspace });
        self.workspace_grant_count += 1;
        Ok(())
    }

    /// Revoke one supervisor-issued workspace grant while preserving grants
    /// for other workspaces. Repeating the operation is harmless.
    pub fn revoke_app_workspace(
        &mut self,
        app_id: AppId,
        workspace: WorkspaceId,
    ) -> Result<(), RegistryError> {
        if !self.entries[..self.count].iter().flatten().any(|entry| entry.app_id == app_id) {
            return Err(RegistryError::NotFound);
        }
        if let Some(index) = self.workspace_grants[..self.workspace_grant_count]
            .iter()
            .position(|grant| grant.is_some_and(|grant| grant.app_id == app_id && grant.workspace == workspace))
        {
            self.workspace_grants.copy_within(index + 1..self.workspace_grant_count, index);
            self.workspace_grant_count -= 1;
            self.workspace_grants[self.workspace_grant_count] = None;
        }
        Ok(())
    }

    fn workspace_allows(&self, app_id: AppId, workspace: WorkspaceId) -> bool {
        self.workspace_grants[..self.workspace_grant_count].iter().flatten()
            .any(|grant| grant.app_id == app_id && grant.workspace == workspace)
    }

    /// Resolve a shared provider from the kernel-owned task-to-workspace map.
    /// The caller cannot supply a workspace ID alongside the request.
    pub fn resolve_for_task(
        &self,
        directory: &TaskDirectory,
        caller: TaskIdentity,
        capability_id: &str,
        input_schema: &str,
        input_schema_version: u16,
    ) -> Result<CapabilityHandle, RegistryError> {
        let workspace = directory.workspace_for(caller).map_err(|_| RegistryError::CallerDenied)?;
        let entry = self.entries[..self.count]
            .iter()
            .flatten()
            .find(|entry| entry.capability_id.as_str() == capability_id)
            .ok_or(RegistryError::NotFound)?;
        if !self.workspace_allows(entry.app_id, workspace) {
            return Err(RegistryError::WorkspaceDenied);
        }
        if entry.input_schema.as_str() != input_schema
            || entry.input_schema_version != input_schema_version
        {
            return Err(RegistryError::SchemaMismatch);
        }
        Ok(handle_from(entry))
    }

    pub fn validate_handle_for_task(
        &self,
        directory: &TaskDirectory,
        handle: CapabilityHandle,
        caller: TaskIdentity,
    ) -> Result<(), RegistryError> {
        let workspace = directory.workspace_for(caller).map_err(|_| RegistryError::CallerDenied)?;
        let Some(entry) = self.entries[..self.count].iter().flatten().find(|entry| {
            entry.app_id == handle.app_id
                && entry.capability_id == handle.capability_id
                && entry.generation == handle.generation
        }) else {
            return Err(RegistryError::StaleGeneration);
        };
        if !self.workspace_allows(entry.app_id, workspace) {
            return Err(RegistryError::WorkspaceDenied);
        }
        Ok(())
    }

    pub fn resolve(
        &self,
        caller: TaskIdentity,
        capability_id: &str,
        input_schema: &str,
        input_schema_version: u16,
    ) -> Result<CapabilityHandle, RegistryError> {
        if caller == 0 {
            return Err(RegistryError::CallerDenied);
        }
        let entry = self.entries[..self.count]
            .iter()
            .flatten()
            .find(|entry| entry.capability_id.as_str() == capability_id)
            .ok_or(RegistryError::NotFound)?;
        if entry.task != Some(caller) {
            return Err(RegistryError::CallerDenied);
        }
        if entry.input_schema.as_str() != input_schema
            || entry.input_schema_version != input_schema_version
        {
            return Err(RegistryError::SchemaMismatch);
        }
        Ok(handle_from(entry))
    }

    pub fn validate_handle(
        &self,
        handle: CapabilityHandle,
        caller: TaskIdentity,
    ) -> Result<(), RegistryError> {
        if caller == 0 {
            return Err(RegistryError::CallerDenied);
        }
        let Some(entry) = self.entries[..self.count].iter().flatten().find(|entry| {
            entry.app_id == handle.app_id
                && entry.capability_id == handle.capability_id
                && entry.generation == handle.generation
        }) else {
            return Err(RegistryError::StaleGeneration);
        };
        if entry.task != Some(caller) {
            return Err(RegistryError::CallerDenied);
        }
        Ok(())
    }

    pub fn revoke_app(&mut self, app_id: AppId, generation: u64) -> Result<(), RegistryError> {
        let mut found = false;
        for entry in self.entries[..self.count].iter().flatten() {
            if entry.app_id == app_id {
                found = true;
                if entry.generation != generation {
                    return Err(RegistryError::StaleGeneration);
                }
            }
        }
        if !found {
            return Err(RegistryError::NotFound);
        }
        let mut write = 0;
        for read in 0..self.count {
            let Some(entry) = self.entries[read] else { continue; };
            if entry.app_id != app_id {
                self.entries[write] = Some(entry);
                write += 1;
            }
        }
        for index in write..self.count {
            self.entries[index] = None;
        }
        self.count = write;
        let mut grant_write = 0;
        for grant_read in 0..self.workspace_grant_count {
            let Some(grant) = self.workspace_grants[grant_read] else { continue; };
            if grant.app_id != app_id {
                self.workspace_grants[grant_write] = Some(grant);
                grant_write += 1;
            }
        }
        for index in grant_write..self.workspace_grant_count {
            self.workspace_grants[index] = None;
        }
        self.workspace_grant_count = grant_write;
        Ok(())
    }
}

fn copy_capability(
    app_id: AppId,
    app_version: [u16; 3],
    generation: u64,
    capability: &CapabilityView<'_>,
) -> Result<CapabilityEntry, RegistryError> {
    let mut permissions = [EMPTY_NAME; MAX_PERMISSIONS_PER_CAPABILITY];
    let mut permission_count = 0;
    for permission in capability.permissions() {
        permissions[permission_count] = Name::parse(permission)?;
        permission_count += 1;
    }
    Ok(CapabilityEntry {
        app_id,
        app_version,
        capability_id: Name::parse(capability.id)?,
        input_schema: Name::parse(capability.input_schema)?,
        input_schema_version: capability.input_schema_version,
        output_schema: Name::parse(capability.output_schema)?,
        output_schema_version: capability.output_schema_version,
        permissions,
        permission_count,
        side_effect_flags: capability.side_effect_flags,
        generation,
        task: None,
    })
}

fn handle_from(entry: &CapabilityEntry) -> CapabilityHandle {
    CapabilityHandle {
        app_id: entry.app_id,
        app_version: entry.app_version,
        capability_id: entry.capability_id,
        input_schema: entry.input_schema,
        input_schema_version: entry.input_schema_version,
        output_schema: entry.output_schema,
        output_schema_version: entry.output_schema_version,
        permissions: entry.permissions,
        permission_count: entry.permission_count,
        side_effect_flags: entry.side_effect_flags,
        generation: entry.generation,
    }
}
