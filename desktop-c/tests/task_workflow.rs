use aios::{
    block::{BlockRead, BlockWrite, Error as IoError, SECTOR},
    browser_sessions::BrowserSessions,
    file_store::Region as FileRegion,
    task_file_service::TaskFileService,
    task_outputs::{Error as OutputError, TaskOutputCapabilities},
    task_workspace::{TaskDirectory, TaskLimits, WorkspaceId},
    web_page::{Error as WebError, FetchError, PageFetcher, Table, TableError, WebPageService, MAX_PAGE_BYTES},
};

const FILE_REGIONS: [FileRegion; 2] = [
    FileRegion { owner: 11, first: 2, sectors: 8 },
    FileRegion { owner: 22, first: 10, sectors: 8 },
];
const PAGE_A: &str = "<html><table><tr><th>item</th><th>count</th></tr><tr><td>alpha</td><td>3</td></tr></table></html>";
const PAGE_B: &str = "<html><table><tr><th>item</th><th>count</th></tr><tr><td>beta</td><td>7</td></tr></table></html>";

struct FixtureFetcher { calls: usize }

impl PageFetcher for FixtureFetcher {
    fn fetch(&mut self, workspace: WorkspaceId, _url: &str, cookie: &[u8], output: &mut [u8]) -> Result<usize, FetchError> {
        self.calls += 1;
        let page = if workspace.get() == 11 && cookie == b"auth=A" {
            PAGE_A.as_bytes()
        } else if workspace.get() == 22 && cookie == b"auth=B" {
            PAGE_B.as_bytes()
        } else {
            return Err(FetchError::InvalidResponse);
        };
        if output.len() < page.len() { return Err(FetchError::ResponseTooLarge); }
        output[..page.len()].copy_from_slice(page);
        Ok(page.len())
    }
}

struct Disk { sectors: Vec<[u8; SECTOR]> }

impl Disk { fn new() -> Self { Self { sectors: vec![[0; SECTOR]; 64] } } }

impl BlockRead for Disk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, output: &mut [u8; SECTOR]) -> Result<(), IoError> {
        *output = *self.sectors.get(lba as usize).ok_or(IoError::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, input: &[u8; SECTOR]) -> Result<(), IoError> {
        *self.sectors.get_mut(lba as usize).ok_or(IoError::Bounds)? = *input;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), IoError> { Ok(()) }
}

fn limits() -> TaskLimits { TaskLimits::new(8, 1024, 2, 3) }

#[test]
fn tasks_fetch_distinct_fixture_pages_and_write_same_named_sheet_and_document() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, a, 1).unwrap();
    sessions.open(&mut directory, b, 1).unwrap();
    sessions.set_cookie(&directory, a, 1, "https://fixture.test", b"auth=A").unwrap();
    sessions.set_cookie(&directory, b, 1, "https://fixture.test", b"auth=B").unwrap();
    let mut peer = FixtureFetcher { calls: 0 };
    let url = "https://fixture.test/table";

    let mut page_a = [0u8; MAX_PAGE_BYTES];
    let mut page_b = [0u8; MAX_PAGE_BYTES];
    {
        let mut web = WebPageService::new(&mut directory, &sessions, &mut peer);
        let len_a = web.fetch(a, 1, &url, &mut page_a).unwrap();
        let len_b = web.fetch(b, 1, &url, &mut page_b).unwrap();
        assert!(page_a[..len_a].windows(5).any(|w| w == b"alpha"));
        assert!(page_b[..len_b].windows(4).any(|w| w == b"beta"));
    }
    assert_eq!(peer.calls, 2);

    let table_a = Table::parse_first(&page_a).unwrap();
    let table_b = Table::parse_first(&page_b).unwrap();
    let mut csv_a = [0u8; 128];
    let mut csv_b = [0u8; 128];
    let mut doc_a = [0u8; 256];
    let mut doc_b = [0u8; 256];
    let csv_a_len = TaskOutputCapabilities::spreadsheet_csv(&mut directory, a, &table_a, &mut csv_a).unwrap();
    let csv_b_len = TaskOutputCapabilities::spreadsheet_csv(&mut directory, b, &table_b, &mut csv_b).unwrap();
    let doc_a_len = TaskOutputCapabilities::document_markdown(&mut directory, a, "Task A", &table_a, &mut doc_a).unwrap();
    let doc_b_len = TaskOutputCapabilities::document_markdown(&mut directory, b, "Task B", &table_b, &mut doc_b).unwrap();

    assert_eq!(&csv_a[..csv_a_len], b"item,count\nalpha,3\n");
    assert_eq!(&csv_b[..csv_b_len], b"item,count\nbeta,7\n");
    assert!(doc_a[..doc_a_len].windows(5).any(|w| w == b"alpha"));
    assert!(doc_b[..doc_b_len].windows(4).any(|w| w == b"beta"));
    assert_eq!(directory.capability_calls(a), Ok(3));
    assert_eq!(directory.capability_calls(b), Ok(3));

    let mut disk = Disk::new();
    {
        let mut files = TaskFileService::new(&mut directory, &mut disk, &FILE_REGIONS).unwrap();
        files.write(a, "/report.csv", &csv_a[..csv_a_len]).unwrap();
        files.write(b, "/report.csv", &csv_b[..csv_b_len]).unwrap();
        files.write(a, "/summary.md", &doc_a[..doc_a_len]).unwrap();
        files.write(b, "/summary.md", &doc_b[..doc_b_len]).unwrap();
        let mut read = [0u8; 128];
        let size = files.read(a, "/report.csv", 0, &mut read).unwrap();
        assert_eq!(&read[..size], b"item,count\nalpha,3\n");
        let size = files.read(b, "/report.csv", 0, &mut read).unwrap();
        assert_eq!(&read[..size], b"item,count\nbeta,7\n");
        let size = files.read(a, "/summary.md", 0, &mut read).unwrap();
        assert_eq!(&read[..size], b"# Task A\n\n| item | count |\n| --- | --- |\n| alpha | 3 |\n");
        let size = files.read(b, "/summary.md", 0, &mut read).unwrap();
        assert_eq!(&read[..size], b"# Task B\n\n| item | count |\n| --- | --- |\n| beta | 7 |\n");
    }
}

struct CountingFetcher { calls: usize, page: &'static [u8] }

impl PageFetcher for CountingFetcher {
    fn fetch(&mut self, _workspace: WorkspaceId, _url: &str, _cookie: &[u8], output: &mut [u8]) -> Result<usize, FetchError> {
        self.calls += 1;
        if output.len() < self.page.len() { return Err(FetchError::ResponseTooLarge); }
        output[..self.page.len()].copy_from_slice(self.page);
        Ok(self.page.len())
    }
}

struct CookieRecorder { len: usize }

impl PageFetcher for CookieRecorder {
    fn fetch(&mut self, _workspace: WorkspaceId, _url: &str, cookie: &[u8], output: &mut [u8]) -> Result<usize, FetchError> {
        self.len = cookie.len();
        if output.len() < PAGE_A.len() { return Err(FetchError::ResponseTooLarge); }
        output[..PAGE_A.len()].copy_from_slice(PAGE_A.as_bytes());
        Ok(PAGE_A.len())
    }
}

#[test]
fn browser_cookie_is_not_sent_to_a_different_origin() {
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, task, 1).unwrap();
    sessions.set_cookie(&directory, task, 1, "https://fixture.test", b"auth=A").unwrap();
    let mut fetcher = CookieRecorder { len: usize::MAX };
    let mut output = [0u8; MAX_PAGE_BYTES];
    let mut web = WebPageService::new(&mut directory, &sessions, &mut fetcher);
    web.fetch(task, 1, "https://other.test/private", &mut output).unwrap();
    drop(web);
    assert_eq!(fetcher.len, 0);
}

#[test]
fn bad_urls_foreign_sessions_and_tiny_buffers_fail_before_partial_output() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, a, 1).unwrap();
    sessions.set_cookie(&directory, a, 1, "https://example.test", b"auth=A").unwrap();
    let mut fetcher = CountingFetcher { calls: 0, page: PAGE_A.as_bytes() };
    let mut output = [0xCC; 8];
    {
        let mut web = WebPageService::new(&mut directory, &sessions, &mut fetcher);
        assert_eq!(web.fetch(a, 1, "file:///etc/passwd", &mut output), Err(WebError::InvalidUrl));
        assert_eq!(web.fetch(b, 1, "http://example.test/", &mut output), Err(WebError::Session(aios::browser_sessions::Error::AccessDenied)));
    }
    assert_eq!(fetcher.calls, 0);
    {
        let mut web = WebPageService::new(&mut directory, &sessions, &mut fetcher);
        assert_eq!(web.fetch(a, 1, "http://example.test/", &mut output), Err(WebError::BufferTooSmall));
    }
    assert_eq!(output, [0xCC; 8]);
    assert_eq!(fetcher.calls, 1);
    assert_eq!(directory.capability_calls(a), Ok(1));
}

#[test]
fn malformed_table_and_small_output_are_rejected_without_changing_output() {
    assert_eq!(Table::parse_first(b"<table><tr><td>bad</tr></table>"), Err(TableError::Malformed));
    let table = Table::parse_first(PAGE_A.as_bytes()).unwrap();
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let mut csv = [0xCC; 1];
    assert_eq!(TaskOutputCapabilities::spreadsheet_csv(&mut directory, task, &table, &mut csv), Err(OutputError::BufferTooSmall));
    assert_eq!(csv, [0xCC; 1]);
    assert_eq!(directory.capability_calls(task), Ok(1));
}

#[test]
fn table_parser_ignores_doctype_and_comments_and_decodes_basic_entities() {
    let html = b"<!DOCTYPE html><!-- an ignored > marker --><table><tr><th>item</th></tr><tr><td>Fish &amp; Chips</td></tr></table>";
    let table = Table::parse_first(html).unwrap();
    assert_eq!(table.cell(1, 0), Some("Fish & Chips"));
}

#[test]
fn page_fetch_stops_at_the_task_capability_quota() {
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, task, 1).unwrap();
    let mut fetcher = CountingFetcher { calls: 0, page: PAGE_A.as_bytes() };
    let mut output = [0u8; MAX_PAGE_BYTES];
    {
        let mut web = WebPageService::new(&mut directory, &sessions, &mut fetcher);
        for _ in 0..3 { web.fetch(task, 1, "https://example.test/table", &mut output).unwrap(); }
        assert_eq!(web.fetch(task, 1, "https://example.test/table", &mut output), Err(WebError::QuotaExceeded));
    }
    assert_eq!(fetcher.calls, 3);
    assert_eq!(directory.capability_calls(task), Ok(3));
}
