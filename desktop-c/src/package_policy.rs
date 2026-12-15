//! Trusted system policy for package ABI, schemas, permissions, and side effects.

use crate::package_format::{CapabilityView, PackageView, MAX_CAPABILITIES, MAX_PERMISSIONS_PER_CAPABILITY};
use crate::package_store::{PackageInstallPolicy, StoreError};

/// Only the test-side-effect bit is recognized by the M2.3 policy layer.
pub const SUPPORTED_SIDE_EFFECT_FLAGS: u16 = 0x0001;
const MAX_POLICY_SCHEMAS: usize = 8;
const MAX_POLICY_GRANTS: usize = 2 * MAX_CAPABILITIES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    InvalidPolicy,
    UnsupportedAbi,
    UnsupportedSchema,
    CapabilityDenied,
    PermissionDenied,
    SideEffectDenied,
}

#[derive(Debug, Clone, Copy)]
pub struct SupportedSchema<'a> {
    pub id: &'a str,
    pub version: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct CapabilityGrant<'a> {
    pub app_id: &'a str,
    pub capability_id: &'a str,
    pub permissions: &'a [&'a str],
    pub side_effect_flags: u16,
}

pub struct PackagePolicy<'a> {
    supported_abi: u16,
    schemas: &'a [SupportedSchema<'a>],
    grants: &'a [CapabilityGrant<'a>],
}

impl<'a> PackagePolicy<'a> {
    pub fn new(
        supported_abi: u16,
        schemas: &'a [SupportedSchema<'a>],
        grants: &'a [CapabilityGrant<'a>],
    ) -> Self {
        Self { supported_abi, schemas, grants }
    }

    pub fn supported_abi(&self) -> u16 { self.supported_abi }

    pub fn check_package(&self, package: &PackageView<'_>) -> Result<(), PolicyError> {
        self.validate_policy()?;
        if self.supported_abi == 0
            || package.abi_min > self.supported_abi
            || package.abi_max < self.supported_abi
        {
            return Err(PolicyError::UnsupportedAbi);
        }
        for capability in package.capabilities() {
            self.authorize_capability(package.app_id, &capability)?;
        }
        Ok(())
    }

    pub fn authorize_capability(
        &self,
        app_id: &str,
        capability: &CapabilityView<'_>,
    ) -> Result<(), PolicyError> {
        self.validate_policy()?;
        if !self.schema_supported(capability.input_schema, capability.input_schema_version)
            || !self.schema_supported(capability.output_schema, capability.output_schema_version)
        {
            return Err(PolicyError::UnsupportedSchema);
        }
        if capability.side_effect_flags & !SUPPORTED_SIDE_EFFECT_FLAGS != 0 {
            return Err(PolicyError::SideEffectDenied);
        }
        let grant = self.grants.iter().find(|grant| {
            grant.app_id == app_id && grant.capability_id == capability.id
        }).ok_or(PolicyError::CapabilityDenied)?;
        if capability.side_effect_flags & !grant.side_effect_flags != 0 {
            return Err(PolicyError::SideEffectDenied);
        }
        for requested in capability.permissions() {
            if !grant.permissions.contains(&requested) {
                return Err(PolicyError::PermissionDenied);
            }
        }
        Ok(())
    }

    pub fn schema_supported(&self, id: &str, version: u16) -> bool {
        self.schemas.iter().any(|schema| schema.id == id && schema.version == version)
    }

    fn validate_policy(&self) -> Result<(), PolicyError> {
        if self.supported_abi == 0
            || self.schemas.len() > MAX_POLICY_SCHEMAS
            || self.grants.len() > MAX_POLICY_GRANTS
        {
            return Err(PolicyError::InvalidPolicy);
        }
        for (index, schema) in self.schemas.iter().enumerate() {
            if !valid_id(schema.id, 32)
                || schema.version == 0
                || self.schemas[..index].iter().any(|prior| prior.id == schema.id && prior.version == schema.version)
            {
                return Err(PolicyError::InvalidPolicy);
            }
        }
        for (index, grant) in self.grants.iter().enumerate() {
            if !valid_id(grant.app_id, 32)
                || !valid_id(grant.capability_id, 32)
                || grant.side_effect_flags & !SUPPORTED_SIDE_EFFECT_FLAGS != 0
                || grant.permissions.len() > MAX_PERMISSIONS_PER_CAPABILITY
                || self.grants[..index].iter().any(|prior| {
                    prior.app_id == grant.app_id && prior.capability_id == grant.capability_id
                })
            {
                return Err(PolicyError::InvalidPolicy);
            }
            for (permission_index, permission) in grant.permissions.iter().enumerate() {
                if !valid_id(permission, 16)
                    || grant.permissions[..permission_index].contains(permission)
                {
                    return Err(PolicyError::InvalidPolicy);
                }
            }
        }
        Ok(())
    }
}

impl PackageInstallPolicy for PackagePolicy<'_> {
    fn authorize(&self, package: &PackageView<'_>) -> Result<(), StoreError> {
        self.check_package(package).map_err(|_| StoreError::PolicyDenied)
    }
}

pub trait RegistryPolicy: PackageInstallPolicy {
    fn supported_abi(&self) -> u16;
    fn schema_supported(&self, id: &str, version: u16) -> bool;
    fn authorize_capability(
        &self,
        app_id: &str,
        capability: &CapabilityView<'_>,
    ) -> Result<(), PolicyError>;
}

impl RegistryPolicy for PackagePolicy<'_> {
    fn supported_abi(&self) -> u16 { self.supported_abi }

    fn schema_supported(&self, id: &str, version: u16) -> bool {
        PackagePolicy::schema_supported(self, id, version)
    }

    fn authorize_capability(
        &self,
        app_id: &str,
        capability: &CapabilityView<'_>,
    ) -> Result<(), PolicyError> {
        PackagePolicy::authorize_capability(self, app_id, capability)
    }
}

fn valid_id(value: &str, max_len: usize) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= max_len
        && bytes.iter().copied().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && (bytes[bytes.len() - 1].is_ascii_lowercase() || bytes[bytes.len() - 1].is_ascii_digit())
}
