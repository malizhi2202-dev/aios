#[path = "support/package_sdk.rs"]
mod package_sdk;

use aios::{
    capability_registry::{CapabilityRegistry, RegistryError},
    elf::{Image, Error as ElfError},
    package_loader::{CapabilityExecutor, CapabilityRequest, InvokeError, PackageLoader},
    package_policy::{CapabilityGrant, PackagePolicy, SupportedSchema},
    package_signature::TrustStore,
    package_store::{AppId, PackageStore},
    task_workspace::{TaskDirectory, TaskLimits, WorkspaceId},
};
use package_sdk::{install, package, scratch, MemoryDisk, INSTALLER, TASK_A, TASK_B};

static SCHEMAS: [SupportedSchema<'static>; 1] = [SupportedSchema { id: "text.v1", version: 1 }];
static PERMISSIONS: [&str; 1] = ["device.log"];
static GRANTS: [CapabilityGrant<'static>; 1] = [CapabilityGrant {
    app_id: "org.example.alpha",
    capability_id: "alpha.echo.v1",
    permissions: &PERMISSIONS,
    side_effect_flags: 1,
}];
static JSON_SCHEMAS: [SupportedSchema<'static>; 2] = [
    SupportedSchema { id: "text.v1", version: 1 },
    SupportedSchema { id: "json.v1", version: 1 },
];
static BETA_GRANTS: [CapabilityGrant<'static>; 1] = [CapabilityGrant {
    app_id: "org.example.beta",
    capability_id: "beta.echo.v1",
    permissions: &PERMISSIONS,
    side_effect_flags: 1,
}];

fn policy<'a>(grants: &'a [CapabilityGrant<'a>]) -> PackagePolicy<'a> {
    PackagePolicy::new(1, &SCHEMAS, grants)
}

fn request<'a>() -> CapabilityRequest<'a> {
    CapabilityRequest {
        input_schema: "text.v1",
        input_schema_version: 1,
        output_schema: "text.v1",
        output_schema_version: 1,
    }
}

fn json_request<'a>() -> CapabilityRequest<'a> {
    CapabilityRequest {
        input_schema: "text.v1",
        input_schema_version: 1,
        output_schema: "json.v1",
        output_schema_version: 1,
    }
}

struct EchoExecutor { calls: usize, overflow: bool }

impl CapabilityExecutor for EchoExecutor {
    fn execute(&mut self, _handle: &aios::capability_registry::CapabilityHandle, image: &Image<'_>, input: &[u8], output: &mut [u8]) -> Result<usize, InvokeError> {
        assert!(image.entry() > 0);
        self.calls += 1;
        if self.overflow { return Ok(output.len() + 1); }
        if input.len() > output.len() { return Err(InvokeError::OutputTooSmall); }
        output[..input.len()].copy_from_slice(input);
        Ok(input.len())
    }

    fn execute_in_workspace(&mut self, handle: &aios::capability_registry::CapabilityHandle, image: &Image<'_>, _workspace: WorkspaceId, input: &[u8], output: &mut [u8]) -> Result<usize, InvokeError> {
        self.execute(handle, image, input, output)
    }
}

struct StructuredExecutor;

impl CapabilityExecutor for StructuredExecutor {
    fn execute(&mut self, _handle: &aios::capability_registry::CapabilityHandle, image: &Image<'_>, input: &[u8], output: &mut [u8]) -> Result<usize, InvokeError> {
        assert!(image.entry() > 0);
        assert_eq!(input, b"beta?");
        let json = br#"{"text":"beta?"}"#;
        if output.len() < json.len() { return Err(InvokeError::OutputTooSmall); }
        output[..json.len()].copy_from_slice(json);
        Ok(json.len())
    }

    fn execute_in_workspace(&mut self, handle: &aios::capability_registry::CapabilityHandle, image: &Image<'_>, _workspace: WorkspaceId, input: &[u8], output: &mut [u8]) -> Result<usize, InvokeError> {
        self.execute(handle, image, input, output)
    }
}

struct WorkspaceExecutor { seen: [u64; 2], calls: usize }

impl CapabilityExecutor for WorkspaceExecutor {
    fn execute(&mut self, _handle: &aios::capability_registry::CapabilityHandle, _image: &Image<'_>, _input: &[u8], _output: &mut [u8]) -> Result<usize, InvokeError> {
        panic!("workspace-aware invocation must pass the caller context")
    }

    fn execute_in_workspace(&mut self, _handle: &aios::capability_registry::CapabilityHandle, _image: &Image<'_>, workspace: WorkspaceId, input: &[u8], output: &mut [u8]) -> Result<usize, InvokeError> {
        self.seen[self.calls] = workspace.get();
        self.calls += 1;
        output[..input.len()].copy_from_slice(input);
        Ok(input.len())
    }
}

fn install_alpha(store: &mut PackageStore<'_, MemoryDisk>, allow: &PackagePolicy<'_>) {
    let bytes = package("org.example.alpha", [1, 0, 0], "alpha.echo.v1", &["device.log"], 1, 1, 1, "text.v1", 1, "text.v1", 1);
    install(store, "org.example.alpha", &bytes, allow).unwrap();
}

fn discover_alpha(store: &mut PackageStore<'_, MemoryDisk>, allow: &PackagePolicy<'_>) -> CapabilityRegistry {
    let mut registry = CapabilityRegistry::discover(store, &TrustStore::test_store(), allow).unwrap();
    registry.bind_app_task(AppId::parse("org.example.alpha").unwrap(), TASK_A).unwrap();
    registry
}

#[test]
fn invokes_only_a_verified_registered_provider_and_returns_bounded_output() {
    let allow = policy(&GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let registry = discover_alpha(&mut store, &allow);
    let input = b"hello package";
    let mut output = [0u8; 32];
    let mut executor = EchoExecutor { calls: 0, overflow: false };
    let length = PackageLoader::invoke(
        &mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", request(), input, &mut output, &mut executor,
    ).unwrap();
    assert_eq!(&output[..length], input);
    assert_eq!(executor.calls, 1);
}

#[test]
fn invokes_json_output_under_the_registered_structured_schema() {
    let allow = PackagePolicy::new(1, &JSON_SCHEMAS, &BETA_GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    let bytes = package("org.example.beta", [1, 0, 0], "beta.echo.v1", &["device.log"], 1, 1, 1,
        "text.v1", 1, "json.v1", 1);
    install(&mut store, "org.example.beta", &bytes, &allow).unwrap();
    let mut registry = CapabilityRegistry::discover(&mut store, &TrustStore::test_store(), &allow).unwrap();
    registry.bind_app_task(AppId::parse("org.example.beta").unwrap(), TASK_B).unwrap();
    let mut output = [0u8; 32];
    let length = PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_B,
        "beta.echo.v1", json_request(), b"beta?", &mut output, &mut StructuredExecutor).unwrap();
    assert_eq!(&output[..length], br#"{"text":"beta?"}"#);
}

#[test]
fn rejects_input_and_output_schema_versions_before_entering_the_provider() {
    let allow = policy(&GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let registry = discover_alpha(&mut store, &allow);
    let mut executor = EchoExecutor { calls: 0, overflow: false };
    let mut output = [0u8; 16];
    let mut bad_input = request();
    bad_input.input_schema_version = 2;
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", bad_input, b"x", &mut output, &mut executor),
        Err(InvokeError::Registry(RegistryError::SchemaMismatch)));
    let mut bad_output = request();
    bad_output.output_schema = "binary.v1";
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", bad_output, b"x", &mut output, &mut executor), Err(InvokeError::SchemaMismatch));
    assert_eq!(executor.calls, 0);
}

#[test]
fn decodes_the_fixed_ring3_request_and_rejects_noncanonical_padding() {
    let mut wire = [0u8; aios::package_loader::CAPABILITY_REQUEST_BYTES];
    wire[..7].copy_from_slice(b"text.v1");
    wire[32..34].copy_from_slice(&1u16.to_le_bytes());
    wire[34..41].copy_from_slice(b"text.v1");
    wire[66..68].copy_from_slice(&1u16.to_le_bytes());
    let request = CapabilityRequest::decode(&wire).unwrap();
    assert_eq!(request.input_schema, "text.v1");
    assert_eq!(request.output_schema_version, 1);
    wire[12] = b'x';
    assert_eq!(CapabilityRequest::decode(&wire).unwrap_err(), InvokeError::SchemaMismatch);
}

#[test]
fn denies_missing_permissions_and_wrong_callers_before_provider_entry() {
    let allow = policy(&GRANTS);
    let deny = policy(&[]);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let registry = discover_alpha(&mut store, &allow);
    let mut executor = EchoExecutor { calls: 0, overflow: false };
    let mut output = [0u8; 16];
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &deny, TASK_A,
        "alpha.echo.v1", request(), b"x", &mut output, &mut executor), Err(InvokeError::PolicyDenied));
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_B,
        "alpha.echo.v1", request(), b"x", &mut output, &mut executor),
        Err(InvokeError::Registry(RegistryError::CallerDenied)));
    assert_eq!(executor.calls, 0);
}

#[test]
fn rejects_invalid_elf_and_bad_entrypoints_before_execution() {
    assert_eq!(PackageLoader::validate_elf(b"not ELF").unwrap_err(), InvokeError::InvalidElf);
    let mut bad_entry = package_sdk::VALID_ELF.to_vec();
    bad_entry[24..32].copy_from_slice(&(aios::elf::START + 0x2000).to_le_bytes());
    assert_eq!(PackageLoader::validate_elf(&bad_entry).unwrap_err(), InvokeError::BadEntrypoint);
    assert_eq!(Image::parse(&bad_entry).unwrap_err(), ElfError::Entry);
}

#[test]
fn rejects_backend_output_overflow_and_stale_handles_after_revocation() {
    let allow = policy(&GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let mut registry = discover_alpha(&mut store, &allow);
    let handle = registry.resolve(TASK_A, "alpha.echo.v1", "text.v1", 1).unwrap();
    let mut output = [0u8; 16];
    let mut executor = EchoExecutor { calls: 0, overflow: true };
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", request(), b"x", &mut output, &mut executor), Err(InvokeError::OutputOverflow));
    assert_eq!(executor.calls, 1);
    registry.revoke_app(AppId::parse("org.example.alpha").unwrap(), handle.generation()).unwrap();
    executor.calls = 0;
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", request(), b"x", &mut output, &mut executor),
        Err(InvokeError::Registry(RegistryError::NotFound)));
    assert_eq!(executor.calls, 0);
}

#[test]
fn uninstall_generation_change_blocks_a_previously_discovered_provider() {
    let allow = policy(&GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let registry = discover_alpha(&mut store, &allow);
    store.uninstall(INSTALLER, AppId::parse("org.example.alpha").unwrap()).unwrap();
    let mut executor = EchoExecutor { calls: 0, overflow: false };
    let mut output = [0u8; 16];
    assert_eq!(PackageLoader::invoke(&mut store, &registry, &TrustStore::test_store(), &allow, TASK_A,
        "alpha.echo.v1", request(), b"x", &mut output, &mut executor),
        Err(InvokeError::Registry(RegistryError::StaleGeneration)));
    assert_eq!(executor.calls, 0);
}

#[test]
fn shared_provider_receives_kernel_resolved_workspace_for_each_task() {
    let allow = policy(&GRANTS);
    let mut disk = MemoryDisk::new();
    let mut scratch = scratch();
    let mut store = PackageStore::new(&mut disk, INSTALLER, &mut scratch).unwrap();
    install_alpha(&mut store, &allow);
    let mut registry = CapabilityRegistry::discover(&mut store, &TrustStore::test_store(), &allow).unwrap();
    let app = AppId::parse("org.example.alpha").unwrap();
    let workspace_a = WorkspaceId::from_kernel(11).unwrap();
    let workspace_b = WorkspaceId::from_kernel(22).unwrap();
    let workspace_outside = WorkspaceId::from_kernel(33).unwrap();
    let mut directory = TaskDirectory::new();
    let task_a = directory.spawn(workspace_a, TaskLimits::new(4, 128, 2, 3)).unwrap();
    let task_b = directory.spawn(workspace_b, TaskLimits::new(4, 128, 2, 3)).unwrap();
    let outsider = directory.spawn(workspace_outside, TaskLimits::new(4, 128, 2, 3)).unwrap();
    registry.bind_app_workspace(app, workspace_a).unwrap();
    registry.bind_app_workspace(app, workspace_b).unwrap();

    let mut executor = WorkspaceExecutor { seen: [0; 2], calls: 0 };
    let mut output_a = [0u8; 16];
    let mut output_b = [0u8; 16];
    let length_a = PackageLoader::invoke_for_task(&mut store, &registry, &directory, &TrustStore::test_store(), &allow,
        task_a, "alpha.echo.v1", request(), b"task-A", &mut output_a, &mut executor).unwrap();
    let length_b = PackageLoader::invoke_for_task(&mut store, &registry, &directory, &TrustStore::test_store(), &allow,
        task_b, "alpha.echo.v1", request(), b"task-B", &mut output_b, &mut executor).unwrap();
    assert_eq!(&output_a[..length_a], b"task-A");
    assert_eq!(&output_b[..length_b], b"task-B");
    assert_eq!(executor.seen, [11, 22]);
    assert_eq!(executor.calls, 2);

    assert_eq!(PackageLoader::invoke_for_task(&mut store, &registry, &directory, &TrustStore::test_store(), &allow,
        outsider, "alpha.echo.v1", request(), b"outside", &mut output_a, &mut executor),
        Err(InvokeError::Registry(RegistryError::WorkspaceDenied)));
    assert_eq!(executor.calls, 2);
}
