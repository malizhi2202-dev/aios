use aios::{
    browser_sessions::{BrowserSessions, Error as SessionError},
    package_store::TaskIdentity,
    task_web_workflow::{Error, TaskPageWorkflow},
    task_workspace::{TaskDirectory, TaskLimits, WorkspaceId},
    web_page::{FetchError, PageFetcher},
};

const PAGE_A: &[u8] = b"<html><table><tr><th>item</th><th>count</th></tr><tr><td>alpha</td><td>3</td></tr></table></html>";
const PAGE_B: &[u8] = b"<html><table><tr><th>item</th><th>count</th></tr><tr><td>beta</td><td>7</td></tr></table></html>";

struct FixtureFetcher { calls: usize }

impl PageFetcher for FixtureFetcher {
    fn fetch(
        &mut self,
        workspace: WorkspaceId,
        url: &str,
        cookie: &[u8],
        output: &mut [u8],
    ) -> Result<usize, FetchError> {
        self.calls += 1;
        if url != "https://fixture.test/table" { return Err(FetchError::InvalidResponse); }
        let page = match (workspace.get(), cookie) {
            (11, b"auth=A") => PAGE_A,
            (22, b"auth=B") => PAGE_B,
            _ => return Err(FetchError::InvalidResponse),
        };
        if output.len() < page.len() { return Err(FetchError::ResponseTooLarge); }
        output[..page.len()].copy_from_slice(page);
        Ok(page.len())
    }
}

fn limits() -> TaskLimits { TaskLimits::new(12, 1024, 2, 8) }

#[test]
fn same_session_id_keeps_web_data_and_exports_workspace_scoped() {
    let mut directory = TaskDirectory::new();
    let task_a: TaskIdentity = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let task_b: TaskIdentity = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, task_a, 1).unwrap();
    sessions.open(&mut directory, task_a, 2).unwrap();
    sessions.open(&mut directory, task_b, 1).unwrap();
    sessions.set_cookie(&directory, task_a, 1, "https://fixture.test", b"auth=A").unwrap();
    sessions.set_cookie(&directory, task_b, 1, "https://fixture.test", b"auth=B").unwrap();

    let mut fetcher = FixtureFetcher { calls: 0 };
    let mut page_a = [0u8; 512];
    let mut csv_a = [0u8; 128];
    let mut document_a = [0u8; 256];
    let result_a = TaskPageWorkflow::capture(
        &mut directory, &sessions, &mut fetcher, task_a, 1,
        "https://fixture.test/table", "Task A",
        &mut page_a, &mut csv_a, &mut document_a,
    ).unwrap();
    assert!(page_a[..result_a.page_bytes].windows(5).any(|window| window == b"alpha"));
    assert_eq!(&csv_a[..result_a.csv_bytes], b"item,count\nalpha,3\n");
    assert_eq!(
        &document_a[..result_a.document_bytes],
        b"# Task A\n\n| item | count |\n| --- | --- |\n| alpha | 3 |\n",
    );

    let mut page_b = [0u8; 512];
    let mut csv_b = [0u8; 128];
    let mut document_b = [0u8; 256];
    let result_b = TaskPageWorkflow::capture(
        &mut directory, &sessions, &mut fetcher, task_b, 2,
        "https://fixture.test/table", "Task B",
        &mut page_b, &mut csv_b, &mut document_b,
    );
    assert_eq!(result_b, Err(Error::Web(aios::web_page::Error::Session(SessionError::AccessDenied))));
    assert_eq!(fetcher.calls, 1, "foreign session must be denied before the fetcher runs");

    let result_b = TaskPageWorkflow::capture(
        &mut directory, &sessions, &mut fetcher, task_b, 1,
        "https://fixture.test/table", "Task B",
        &mut page_b, &mut csv_b, &mut document_b,
    ).unwrap();
    assert!(page_b[..result_b.page_bytes].windows(4).any(|window| window == b"beta"));
    assert_eq!(&csv_b[..result_b.csv_bytes], b"item,count\nbeta,7\n");
    assert_eq!(
        &document_b[..result_b.document_bytes],
        b"# Task B\n\n| item | count |\n| --- | --- |\n| beta | 7 |\n",
    );
    assert_eq!(fetcher.calls, 2);
    assert_eq!(directory.capability_calls(task_a), Ok(3));
    assert_eq!(directory.capability_calls(task_b), Ok(3));
}

#[test]
fn failed_render_leaves_all_caller_buffers_unchanged() {
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, task, 1).unwrap();
    sessions.set_cookie(&directory, task, 1, "https://fixture.test", b"auth=A").unwrap();
    let mut fetcher = FixtureFetcher { calls: 0 };
    let mut page = [0xCC; 512];
    let mut csv = [0xCC; 1];
    let mut document = [0xCC; 256];
    assert_eq!(
        TaskPageWorkflow::capture(
            &mut directory, &sessions, &mut fetcher, task, 1,
            "https://fixture.test/table", "Task A",
            &mut page, &mut csv, &mut document,
        ),
        Err(Error::Output(aios::task_outputs::Error::BufferTooSmall)),
    );
    assert!(page.iter().all(|byte| *byte == 0xCC));
    assert_eq!(csv, [0xCC; 1]);
    assert!(document.iter().all(|byte| *byte == 0xCC));
}
