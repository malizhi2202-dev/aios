//! Task-scoped spreadsheet and document serialization capabilities.

use crate::{
    package_store::TaskIdentity,
    task_workspace::{self, TaskDirectory},
    web_page::{Table, TableError},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Task(task_workspace::Error),
    QuotaExceeded,
    BufferTooSmall,
    Table(TableError),
}

pub struct TaskOutputCapabilities;

impl TaskOutputCapabilities {
    pub fn spreadsheet_csv(
        directory: &mut TaskDirectory,
        task: TaskIdentity,
        table: &Table,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        directory.charge_capability_call(task).map_err(map_task_error)?;
        table.write_csv(output).map_err(map_table_error)
    }

    pub fn document_markdown(
        directory: &mut TaskDirectory,
        task: TaskIdentity,
        title: &str,
        table: &Table,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        directory.charge_capability_call(task).map_err(map_task_error)?;
        table.write_markdown(title, output).map_err(map_table_error)
    }
}

fn map_task_error(error: task_workspace::Error) -> Error {
    if error == task_workspace::Error::QuotaExceeded { Error::QuotaExceeded } else { Error::Task(error) }
}

fn map_table_error(error: TableError) -> Error {
    if error == TableError::BufferTooSmall { Error::BufferTooSmall } else { Error::Table(error) }
}
