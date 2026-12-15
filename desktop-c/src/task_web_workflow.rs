//! One bounded task-scoped page capture and CSV/Markdown export pipeline.

use crate::{
    browser_sessions::BrowserSessions,
    package_store::TaskIdentity,
    task_outputs::{self, TaskOutputCapabilities},
    task_workspace::TaskDirectory,
    web_page::{self, PageFetcher, Table, TableError, WebPageService, MAX_PAGE_BYTES, MAX_RENDERED_BYTES},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactLengths {
    pub page_bytes: usize,
    pub csv_bytes: usize,
    pub document_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Web(web_page::Error),
    Table(TableError),
    Output(task_outputs::Error),
}

pub struct TaskPageWorkflow;

impl TaskPageWorkflow {
    /// Fetches through the task's workspace-scoped browser session, extracts
    /// the first bounded HTML table, and renders task-scoped CSV and Markdown.
    /// Caller buffers are updated only after the entire pipeline succeeds.
    pub fn capture<F: PageFetcher>(
        directory: &mut TaskDirectory,
        sessions: &BrowserSessions,
        fetcher: &mut F,
        task: TaskIdentity,
        session_id: u64,
        url: &str,
        title: &str,
        page_output: &mut [u8],
        csv_output: &mut [u8],
        document_output: &mut [u8],
    ) -> Result<ArtifactLengths, Error> {
        let mut page = [0u8; MAX_PAGE_BYTES];
        let page_bytes = {
            let mut service = WebPageService::new(directory, sessions, fetcher);
            service.fetch(task, session_id, url, &mut page).map_err(Error::Web)?
        };
        let table = Table::parse_first(&page[..page_bytes]).map_err(Error::Table)?;
        let mut csv = [0u8; MAX_RENDERED_BYTES];
        let mut document = [0u8; MAX_RENDERED_BYTES];
        let csv_bytes = TaskOutputCapabilities::spreadsheet_csv(directory, task, &table, &mut csv)
            .map_err(Error::Output)?;
        let document_bytes = TaskOutputCapabilities::document_markdown(directory, task, title, &table, &mut document)
            .map_err(Error::Output)?;

        if page_output.len() < page_bytes { return Err(Error::Web(web_page::Error::BufferTooSmall)); }
        if csv_output.len() < csv_bytes { return Err(Error::Output(task_outputs::Error::BufferTooSmall)); }
        if document_output.len() < document_bytes { return Err(Error::Output(task_outputs::Error::BufferTooSmall)); }

        page_output[..page_bytes].copy_from_slice(&page[..page_bytes]);
        csv_output[..csv_bytes].copy_from_slice(&csv[..csv_bytes]);
        document_output[..document_bytes].copy_from_slice(&document[..document_bytes]);
        Ok(ArtifactLengths { page_bytes, csv_bytes, document_bytes })
    }
}
