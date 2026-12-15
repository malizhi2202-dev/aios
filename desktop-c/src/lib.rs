#![no_std]

mod cjk_glyphs;

#[cfg(not(target_os = "uefi"))]
extern crate alloc;

pub mod memory;

pub mod ipc;

pub mod elf;

pub mod package_format;

pub mod package_signature;

#[cfg(not(target_os = "uefi"))]
pub mod package_builder;

pub mod package_store;

pub mod package_catalog;

pub mod package_service;

pub mod package_loader;

pub mod package_policy;

pub mod capability_registry;

pub mod task_frames;

pub mod task_workspace;

pub mod boot_bundle;

pub mod block;

pub mod browser_sessions;

pub mod journal;

pub mod workspace_store;

pub mod file_store;

pub mod task_file_service;

pub mod task_coordinator;

pub mod task_outputs;
pub mod task_web_workflow;

pub mod web_page;

pub mod approval_recovery;

pub mod agent_harness;
pub mod desktop_intent;
pub mod desktop_calc;
pub mod guest_info;
pub mod aios_cap;

pub mod display;

pub mod input;

pub mod audio;
pub mod transcription;

pub mod shell;

pub mod workbench;
