//! File operations bound to the workspace resolved from a kernel task ID.

use crate::{
    block::{BlockWrite, DeviceFence},
    file_store::{self, FileStore, PathEntry, Region},
    package_store::TaskIdentity,
    task_workspace::{self, TaskDirectory},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Task(task_workspace::Error),
    Store(file_store::Error),
    QuotaExceeded,
}

pub struct TaskFileService<'a, D> {
    directory: &'a mut TaskDirectory,
    store: FileStore<'a, D>,
}

impl<'a, D: BlockWrite> TaskFileService<'a, D> {
    pub fn new(
        directory: &'a mut TaskDirectory,
        device: &'a mut D,
        regions: &'a [Region],
    ) -> Result<Self, Error> {
        let store = FileStore::new(device, regions).map_err(Error::Store)?;
        Ok(Self { directory, store })
    }

    /// Create a workspace file view that shares a supervisor-owned backend
    /// fence with the approval journal on the same serialized device.
    pub fn new_with_fence(
        directory: &'a mut TaskDirectory,
        device: &'a mut D,
        regions: &'a [Region],
        shared_fence: &'a mut DeviceFence,
    ) -> Result<Self, Error> {
        let store = FileStore::new_with_fence(device, regions, shared_fence).map_err(Error::Store)?;
        Ok(Self { directory, store })
    }

    fn workspace(&self, task: TaskIdentity) -> Result<u64, Error> {
        self.directory.workspace_for(task).map(|workspace| workspace.get()).map_err(Error::Task)
    }

    pub fn file_bytes(&self, task: TaskIdentity) -> Result<u64, Error> {
        self.directory.file_bytes(task).map_err(Error::Task)
    }

    pub fn generation(&mut self, task: TaskIdentity) -> Result<u64, Error> {
        let workspace = self.workspace(task)?;
        self.store.generation(workspace, workspace).map_err(Error::Store)
    }

    pub fn read(
        &mut self,
        task: TaskIdentity,
        path: &str,
        offset: u32,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let workspace = self.workspace(task)?;
        self.store.read(workspace, workspace, path, offset, output).map_err(Error::Store)
    }

    pub fn list(&mut self, task: TaskIdentity, output: &mut [PathEntry]) -> Result<usize, Error> {
        let workspace = self.workspace(task)?;
        self.store.list(workspace, workspace, output).map_err(Error::Store)
    }

    pub fn write(&mut self, task: TaskIdentity, path: &str, bytes: &[u8]) -> Result<u64, Error> {
        let workspace = self.workspace(task)?;
        let old_size = self.store.file_size(workspace, workspace, path)
            .map_err(Error::Store)?.unwrap_or(0);
        let current_total = self.store.total_bytes(workspace, workspace).map_err(Error::Store)?;
        let new_total = current_total
            .checked_sub(u64::from(old_size))
            .and_then(|value| value.checked_add(bytes.len() as u64))
            .ok_or(Error::QuotaExceeded)?;
        self.directory.check_file_bytes(task, new_total).map_err(map_task_error)?;
        let generation = self.store.write(workspace, workspace, path, bytes).map_err(Error::Store)?;
        self.directory.set_file_bytes(task, new_total).map_err(map_task_error)?;
        Ok(generation)
    }

    pub fn write_if_generation(
        &mut self,
        task: TaskIdentity,
        path: &str,
        bytes: &[u8],
        expected_generation: u64,
    ) -> Result<u64, Error> {
        let workspace = self.workspace(task)?;
        let current_generation = self.store.generation(workspace, workspace).map_err(Error::Store)?;
        if current_generation != expected_generation { return Err(Error::Store(file_store::Error::Conflict)); }
        let old_size = self.store.file_size(workspace, workspace, path)
            .map_err(Error::Store)?.unwrap_or(0);
        let current_total = self.store.total_bytes(workspace, workspace).map_err(Error::Store)?;
        let new_total = current_total
            .checked_sub(u64::from(old_size))
            .and_then(|value| value.checked_add(bytes.len() as u64))
            .ok_or(Error::QuotaExceeded)?;
        self.directory.check_file_bytes(task, new_total).map_err(map_task_error)?;
        let generation = self.store.write_if_generation(workspace, workspace, path, bytes, expected_generation)
            .map_err(Error::Store)?;
        self.directory.set_file_bytes(task, new_total).map_err(map_task_error)?;
        Ok(generation)
    }

    pub fn delete(&mut self, task: TaskIdentity, path: &str) -> Result<u64, Error> {
        let workspace = self.workspace(task)?;
        let old_size = self.store.file_size(workspace, workspace, path)
            .map_err(Error::Store)?.ok_or(Error::Store(file_store::Error::NotFound))?;
        let current_total = self.store.total_bytes(workspace, workspace).map_err(Error::Store)?;
        let new_total = current_total.checked_sub(u64::from(old_size)).ok_or(Error::QuotaExceeded)?;
        self.directory.check_file_bytes(task, new_total).map_err(map_task_error)?;
        let generation = self.store.delete(workspace, workspace, path).map_err(Error::Store)?;
        self.directory.set_file_bytes(task, new_total).map_err(map_task_error)?;
        Ok(generation)
    }

    pub fn delete_if_generation(
        &mut self,
        task: TaskIdentity,
        path: &str,
        expected_generation: u64,
    ) -> Result<u64, Error> {
        let workspace = self.workspace(task)?;
        let current_generation = self.store.generation(workspace, workspace).map_err(Error::Store)?;
        if current_generation != expected_generation { return Err(Error::Store(file_store::Error::Conflict)); }
        let old_size = self.store.file_size(workspace, workspace, path)
            .map_err(Error::Store)?.ok_or(Error::Store(file_store::Error::NotFound))?;
        let current_total = self.store.total_bytes(workspace, workspace).map_err(Error::Store)?;
        let new_total = current_total.checked_sub(u64::from(old_size)).ok_or(Error::QuotaExceeded)?;
        self.directory.check_file_bytes(task, new_total).map_err(map_task_error)?;
        let generation = self.store.delete_if_generation(workspace, workspace, path, expected_generation)
            .map_err(Error::Store)?;
        self.directory.set_file_bytes(task, new_total).map_err(map_task_error)?;
        Ok(generation)
    }
}

fn map_task_error(error: task_workspace::Error) -> Error {
    if error == task_workspace::Error::QuotaExceeded { Error::QuotaExceeded } else { Error::Task(error) }
}
