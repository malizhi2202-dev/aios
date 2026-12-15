//! Validated, single-call package capability execution boundary.

use crate::{
    block::BlockWrite,
    capability_registry::{CapabilityHandle, CapabilityRegistry, RegistryError},
    elf::{Image, Error as ElfError},
    package_policy::RegistryPolicy,
    package_signature::{SignatureError, TrustStore},
    package_store::{AppId, PackageStore, StoreError, TaskIdentity},
    task_workspace::{TaskDirectory, WorkspaceId},
};

pub const MAX_CAPABILITY_IO_BYTES: usize = 2048;
pub const CAPABILITY_REQUEST_BYTES: usize = 68;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilityRequest<'a> {
    pub input_schema: &'a str,
    pub input_schema_version: u16,
    pub output_schema: &'a str,
    pub output_schema_version: u16,
}

impl<'a> CapabilityRequest<'a> {
    pub fn decode(bytes: &'a [u8; CAPABILITY_REQUEST_BYTES]) -> Result<Self, InvokeError> {
        let input_schema = decode_schema(&bytes[..32])?;
        let output_schema = decode_schema(&bytes[34..66])?;
        let input_schema_version = u16::from_le_bytes(bytes[32..34].try_into().map_err(|_| InvokeError::SchemaMismatch)?);
        let output_schema_version = u16::from_le_bytes(bytes[66..68].try_into().map_err(|_| InvokeError::SchemaMismatch)?);
        if input_schema_version == 0 || output_schema_version == 0 { return Err(InvokeError::SchemaMismatch); }
        Ok(Self { input_schema, input_schema_version, output_schema, output_schema_version })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvokeError {
    Registry(RegistryError),
    Store(StoreError),
    Signature(SignatureError),
    InvalidElf,
    BadEntrypoint,
    SchemaMismatch,
    PolicyDenied,
    PackageChanged,
    InputTooLarge,
    OutputTooLarge,
    OutputTooSmall,
    OutputOverflow,
    ProviderFailed,
}

pub trait CapabilityExecutor {
    fn execute(
        &mut self,
        handle: &CapabilityHandle,
        image: &Image<'_>,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, InvokeError>;

    fn execute_in_workspace(
        &mut self,
        handle: &CapabilityHandle,
        image: &Image<'_>,
        workspace: WorkspaceId,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, InvokeError>;
}

pub struct PreparedCapability<'a> {
    pub handle: CapabilityHandle,
    pub image: Image<'a>,
}

pub struct PreparedWorkspaceCapability<'a> {
    pub handle: CapabilityHandle,
    pub image: Image<'a>,
    pub workspace: WorkspaceId,
}

pub struct PackageLoader;

impl PackageLoader {
    pub fn validate_elf(bytes: &[u8]) -> Result<Image<'_>, InvokeError> {
        Image::parse(bytes).map_err(|error| match error {
            ElfError::Entry => InvokeError::BadEntrypoint,
            _ => InvokeError::InvalidElf,
        })
    }

    pub fn invoke<D: BlockWrite, P: RegistryPolicy, E: CapabilityExecutor>(
        store: &mut PackageStore<'_, D>,
        registry: &CapabilityRegistry,
        verifier: &TrustStore<'_>,
        policy: &P,
        caller: TaskIdentity,
        capability_id: &str,
        request: CapabilityRequest<'_>,
        input: &[u8],
        output: &mut [u8],
        executor: &mut E,
    ) -> Result<usize, InvokeError> {
        if input.len() > MAX_CAPABILITY_IO_BYTES { return Err(InvokeError::InputTooLarge); }
        if output.len() > MAX_CAPABILITY_IO_BYTES { return Err(InvokeError::OutputTooLarge); }
        let prepared = Self::prepare(store, registry, verifier, policy, caller, capability_id, request)?;
        let produced = executor.execute(&prepared.handle, &prepared.image, input, output)?;
        if produced > output.len() { return Err(InvokeError::OutputOverflow); }
        Ok(produced)
    }

    /// Invoke a provider shared by multiple tasks. Workspace identity comes
    /// from the supervisor's task directory and is passed separately from
    /// request data to the trusted executor.
    pub fn invoke_for_task<D: BlockWrite, P: RegistryPolicy, E: CapabilityExecutor>(
        store: &mut PackageStore<'_, D>,
        registry: &CapabilityRegistry,
        directory: &TaskDirectory,
        verifier: &TrustStore<'_>,
        policy: &P,
        caller: TaskIdentity,
        capability_id: &str,
        request: CapabilityRequest<'_>,
        input: &[u8],
        output: &mut [u8],
        executor: &mut E,
    ) -> Result<usize, InvokeError> {
        if input.len() > MAX_CAPABILITY_IO_BYTES { return Err(InvokeError::InputTooLarge); }
        if output.len() > MAX_CAPABILITY_IO_BYTES { return Err(InvokeError::OutputTooLarge); }
        let prepared = Self::prepare_for_task(
            store, registry, directory, verifier, policy, caller, capability_id, request,
        )?;
        let produced = executor.execute_in_workspace(
            &prepared.handle, &prepared.image, prepared.workspace, input, output,
        )?;
        if produced > output.len() { return Err(InvokeError::OutputOverflow); }
        Ok(produced)
    }

    pub fn prepare<'a, D: BlockWrite, P: RegistryPolicy>(
        store: &'a mut PackageStore<'_, D>,
        registry: &CapabilityRegistry,
        verifier: &TrustStore<'_>,
        policy: &P,
        caller: TaskIdentity,
        capability_id: &str,
        request: CapabilityRequest<'_>,
    ) -> Result<PreparedCapability<'a>, InvokeError> {
        let handle = registry.resolve(
            caller,
            capability_id,
            request.input_schema,
            request.input_schema_version,
        ).map_err(InvokeError::Registry)?;
        registry.validate_handle(handle, caller).map_err(InvokeError::Registry)?;
        Self::prepare_handle(store, verifier, policy, handle, request)
    }

    pub fn prepare_for_task<'a, D: BlockWrite, P: RegistryPolicy>(
        store: &'a mut PackageStore<'_, D>,
        registry: &CapabilityRegistry,
        directory: &TaskDirectory,
        verifier: &TrustStore<'_>,
        policy: &P,
        caller: TaskIdentity,
        capability_id: &str,
        request: CapabilityRequest<'_>,
    ) -> Result<PreparedWorkspaceCapability<'a>, InvokeError> {
        let workspace = directory.workspace_for(caller)
            .map_err(|_| InvokeError::Registry(RegistryError::CallerDenied))?;
        let handle = registry.resolve_for_task(
            directory,
            caller,
            capability_id,
            request.input_schema,
            request.input_schema_version,
        ).map_err(InvokeError::Registry)?;
        registry.validate_handle_for_task(directory, handle, caller)
            .map_err(InvokeError::Registry)?;
        let prepared = Self::prepare_handle(store, verifier, policy, handle, request)?;
        Ok(PreparedWorkspaceCapability { handle: prepared.handle, image: prepared.image, workspace })
    }

    fn prepare_handle<'a, D: BlockWrite, P: RegistryPolicy>(
        store: &'a mut PackageStore<'_, D>,
        verifier: &TrustStore<'_>,
        policy: &P,
        handle: CapabilityHandle,
        request: CapabilityRequest<'_>,
    ) -> Result<PreparedCapability<'a>, InvokeError> {
        if handle.output_schema() != request.output_schema
            || handle.output_schema_version() != request.output_schema_version
        {
            return Err(InvokeError::SchemaMismatch);
        }
        if policy.supported_abi() == 0 { return Err(InvokeError::PolicyDenied); }

        let installer = store.trusted_installer_identity();
        let installed = store.list_installed(installer).map_err(InvokeError::Store)?;
        if installed.generation() != handle.generation() {
            return Err(InvokeError::Registry(RegistryError::StaleGeneration));
        }
        let app_id = AppId::parse(handle.app_id()).map_err(InvokeError::Store)?;
        let metadata = installed.iter().find(|entry| entry.app_id == app_id)
            .ok_or(InvokeError::PackageChanged)?;
        if metadata.version != handle.app_version() {
            return Err(InvokeError::PackageChanged);
        }
        let package = store.open_installed(installer, app_id).map_err(InvokeError::Store)?;
        verifier.verify(&package).map_err(InvokeError::Signature)?;
        if package.app_id != handle.app_id() || package.app_version != handle.app_version()
            || package.abi_min > policy.supported_abi() || package.abi_max < policy.supported_abi()
        {
            return Err(InvokeError::PackageChanged);
        }
        let capability = package.capabilities().find(|capability| capability.id == handle.capability_id())
            .ok_or(InvokeError::PackageChanged)?;
        if capability.input_schema != handle.input_schema()
            || capability.input_schema_version != handle.input_schema_version()
            || capability.output_schema != handle.output_schema()
            || capability.output_schema_version != handle.output_schema_version()
        {
            return Err(InvokeError::PackageChanged);
        }
        policy.authorize_capability(package.app_id, &capability)
            .map_err(|_| InvokeError::PolicyDenied)?;
        let image = Self::validate_elf(package.elf)?;
        Ok(PreparedCapability { handle, image })
    }
}

fn decode_schema(bytes: &[u8]) -> Result<&str, InvokeError> {
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
    if end == 0 || bytes[end..].iter().any(|byte| *byte != 0) { return Err(InvokeError::SchemaMismatch); }
    let value = core::str::from_utf8(&bytes[..end]).map_err(|_| InvokeError::SchemaMismatch)?;
    if !value.as_bytes().iter().copied().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')) {
        return Err(InvokeError::SchemaMismatch);
    }
    Ok(value)
}
