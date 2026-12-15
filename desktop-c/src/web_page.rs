//! Workspace-scoped page fetch boundary and bounded HTML table extraction.

use crate::{
    browser_sessions::{self, BrowserSessions, MAX_COOKIE_BYTES},
    package_store::TaskIdentity,
    task_workspace::{self, TaskDirectory, WorkspaceId},
};

pub const MAX_PAGE_BYTES: usize = 2048;
pub const MAX_URL_BYTES: usize = 256;
pub const MAX_TABLE_ROWS: usize = 8;
pub const MAX_TABLE_COLUMNS: usize = 4;
pub const MAX_CELL_BYTES: usize = 64;
pub const MAX_RENDERED_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchError {
    Transport,
    InvalidResponse,
    ResponseTooLarge,
}

pub trait PageFetcher {
    fn fetch(
        &mut self,
        workspace: WorkspaceId,
        url: &str,
        cookie: &[u8],
        output: &mut [u8],
    ) -> Result<usize, FetchError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Task(task_workspace::Error),
    Session(browser_sessions::Error),
    QuotaExceeded,
    InvalidUrl,
    Fetch(FetchError),
    ResponseTooLarge,
    BufferTooSmall,
}

pub struct WebPageService<'a, F> {
    directory: &'a mut TaskDirectory,
    sessions: &'a BrowserSessions,
    fetcher: &'a mut F,
}

impl<'a, F: PageFetcher> WebPageService<'a, F> {
    pub fn new(
        directory: &'a mut TaskDirectory,
        sessions: &'a BrowserSessions,
        fetcher: &'a mut F,
    ) -> Self {
        Self { directory, sessions, fetcher }
    }

    pub fn fetch(
        &mut self,
        task: TaskIdentity,
        session_id: u64,
        url: &str,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        if !valid_url(url) { return Err(Error::InvalidUrl); }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        let origin = url_origin(url).ok_or(Error::InvalidUrl)?;
        let mut cookie = [0u8; MAX_COOKIE_BYTES];
        let cookie_len = self.sessions.cookie(self.directory, task, session_id, origin, &mut cookie)
            .map_err(Error::Session)?;
        self.directory.charge_capability_call(task).map_err(map_task_error)?;

        let mut page = [0u8; MAX_PAGE_BYTES];
        let length = self.fetcher.fetch(workspace, url, &cookie[..cookie_len], &mut page)
            .map_err(Error::Fetch)?;
        if length > page.len() { return Err(Error::ResponseTooLarge); }
        if output.len() < length { return Err(Error::BufferTooSmall); }
        output[..length].copy_from_slice(&page[..length]);
        Ok(length)
    }
}

fn map_task_error(error: task_workspace::Error) -> Error {
    if error == task_workspace::Error::QuotaExceeded { Error::QuotaExceeded } else { Error::Task(error) }
}

fn valid_url(url: &str) -> bool {
    if url.is_empty() || url.len() > MAX_URL_BYTES || !url.is_ascii()
        || url.bytes().any(|byte| byte <= b' ' || byte == 0x7f || byte == b'\\' || byte == b'#')
    {
        return false;
    }
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"));
    let Some(rest) = rest else { return false; };
    let authority = rest.split(['/', '?']).next().unwrap_or("");
    !authority.is_empty() && !authority.contains('@')
}

fn url_origin(url: &str) -> Option<&str> {
    let (scheme, rest) = if let Some(rest) = url.strip_prefix("https://") {
        ("https://", rest)
    } else if let Some(rest) = url.strip_prefix("http://") {
        ("http://", rest)
    } else {
        return None;
    };
    let authority_len = rest.find(['/', '?']).unwrap_or(rest.len());
    if authority_len == 0 || rest[..authority_len].contains('@') {
        return None;
    }
    Some(&url[..scheme.len() + authority_len])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableError {
    NoTable,
    Malformed,
    TooManyRows,
    TooManyColumns,
    CellTooLarge,
    BufferTooSmall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cell {
    bytes: [u8; MAX_CELL_BYTES],
    len: usize,
}

impl Cell {
    const EMPTY: Self = Self { bytes: [0; MAX_CELL_BYTES], len: 0 };
    fn as_bytes(&self) -> &[u8] { &self.bytes[..self.len] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table {
    cells: [[Cell; MAX_TABLE_COLUMNS]; MAX_TABLE_ROWS],
    rows: usize,
    columns: usize,
}

#[derive(Clone, Copy)]
struct Tag<'a> {
    start: usize,
    end: usize,
    closing: bool,
    name: &'a [u8],
}

impl Table {
    pub fn parse_first(html: &[u8]) -> Result<Self, TableError> {
        core::str::from_utf8(html).map_err(|_| TableError::Malformed)?;
        let mut table = Self { cells: [[Cell::EMPTY; MAX_TABLE_COLUMNS]; MAX_TABLE_ROWS], rows: 0, columns: 0 };
        let mut position = 0;
        let open = loop {
            let tag = next_tag(html, position)?.ok_or(TableError::NoTable)?;
            position = tag.end + 1;
            if !tag.closing && tag.name.eq_ignore_ascii_case(b"table") { break tag; }
        };

        let mut cursor = open.end + 1;
        let mut row_open = false;
        let mut row_columns = 0usize;
        let mut cell_open: Option<(&[u8], usize)> = None;
        let mut table_closed = false;
        while let Some(tag) = next_tag(html, cursor)? {
            if tag.start <= open.start { return Err(TableError::Malformed); }
            cursor = tag.end + 1;
            if let Some((cell_name, content_start)) = cell_open {
                if tag.closing && tag.name.eq_ignore_ascii_case(cell_name) {
                    if row_columns >= MAX_TABLE_COLUMNS { return Err(TableError::TooManyColumns); }
                    table.cells[table.rows][row_columns] = parse_cell(&html[content_start..tag.start])?;
                    row_columns += 1;
                    cell_open = None;
                }
                continue;
            }
            if tag.name.eq_ignore_ascii_case(b"table") {
                if tag.closing { table_closed = true; break; }
                return Err(TableError::Malformed);
            }
            if tag.name.eq_ignore_ascii_case(b"tr") {
                if tag.closing {
                    if !row_open || row_columns == 0 { return Err(TableError::Malformed); }
                    if table.rows == MAX_TABLE_ROWS { return Err(TableError::TooManyRows); }
                    table.columns = table.columns.max(row_columns);
                    table.rows += 1;
                    row_columns = 0;
                    row_open = false;
                } else {
                    if row_open || table.rows == MAX_TABLE_ROWS { return Err(TableError::TooManyRows); }
                    row_open = true;
                }
                continue;
            }
            if tag.name.eq_ignore_ascii_case(b"td") || tag.name.eq_ignore_ascii_case(b"th") {
                if tag.closing || !row_open { return Err(TableError::Malformed); }
                if row_columns == MAX_TABLE_COLUMNS { return Err(TableError::TooManyColumns); }
                cell_open = Some((tag.name, tag.end + 1));
            }
        }
        if !table_closed || cell_open.is_some() || row_open || table.rows == 0 || table.columns == 0 {
            return Err(TableError::Malformed);
        }
        Ok(table)
    }

    pub fn rows(&self) -> usize { self.rows }
    pub fn columns(&self) -> usize { self.columns }

    pub fn cell(&self, row: usize, column: usize) -> Option<&str> {
        if row >= self.rows || column >= self.columns { return None; }
        core::str::from_utf8(self.cells[row][column].as_bytes()).ok()
    }

    pub fn write_csv(&self, output: &mut [u8]) -> Result<usize, TableError> {
        let mut scratch = [0u8; MAX_RENDERED_BYTES];
        let mut cursor = 0;
        for row in 0..self.rows {
            for column in 0..self.columns {
                if column != 0 { push(&mut scratch, &mut cursor, b',')?; }
                let cell = self.cells[row][column].as_bytes();
                let quote = cell.iter().any(|byte| matches!(*byte, b',' | b'"' | b'\n' | b'\r'));
                if quote { push(&mut scratch, &mut cursor, b'"')?; }
                for &byte in cell {
                    if byte == b'"' { push(&mut scratch, &mut cursor, b'"')?; }
                    push(&mut scratch, &mut cursor, byte)?;
                }
                if quote { push(&mut scratch, &mut cursor, b'"')?; }
            }
            push(&mut scratch, &mut cursor, b'\n')?;
        }
        if output.len() < cursor { return Err(TableError::BufferTooSmall); }
        output[..cursor].copy_from_slice(&scratch[..cursor]);
        Ok(cursor)
    }

    pub fn write_markdown(&self, title: &str, output: &mut [u8]) -> Result<usize, TableError> {
        if title.len() > 128 || title.bytes().any(|byte| byte == b'\n' || byte == b'\r' || byte < b' ') {
            return Err(TableError::Malformed);
        }
        let mut scratch = [0u8; MAX_RENDERED_BYTES];
        let mut cursor = 0;
        for &byte in b"# " { push(&mut scratch, &mut cursor, byte)?; }
        for &byte in title.as_bytes() { push(&mut scratch, &mut cursor, byte)?; }
        for &byte in b"\n\n" { push(&mut scratch, &mut cursor, byte)?; }
        for row in 0..self.rows {
            push(&mut scratch, &mut cursor, b'|')?;
            for column in 0..self.columns {
                push(&mut scratch, &mut cursor, b' ')?;
                for &byte in self.cells[row][column].as_bytes() {
                    if byte == b'|' { push(&mut scratch, &mut cursor, b'\\')?; }
                    push(&mut scratch, &mut cursor, byte)?;
                }
                for &byte in b" |" { push(&mut scratch, &mut cursor, byte)?; }
            }
            push(&mut scratch, &mut cursor, b'\n')?;
            if row == 0 {
                push(&mut scratch, &mut cursor, b'|')?;
                for _ in 0..self.columns { for &byte in b" --- |" { push(&mut scratch, &mut cursor, byte)?; } }
                push(&mut scratch, &mut cursor, b'\n')?;
            }
        }
        if output.len() < cursor { return Err(TableError::BufferTooSmall); }
        output[..cursor].copy_from_slice(&scratch[..cursor]);
        Ok(cursor)
    }
}

fn next_tag(bytes: &[u8], from: usize) -> Result<Option<Tag<'_>>, TableError> {
    let mut search_from = from;
    loop {
        let Some(relative_start) = bytes[search_from..].iter().position(|byte| *byte == b'<') else { return Ok(None); };
        let start = search_from + relative_start;
        if bytes[start..].starts_with(b"<!--") {
            let comment_start = start + 4;
            let Some(relative_end) = bytes[comment_start..].windows(3).position(|window| window == b"-->") else {
                return Err(TableError::Malformed);
            };
            search_from = comment_start + relative_end + 3;
            continue;
        }
        let Some(relative_end) = bytes[start + 1..].iter().position(|byte| *byte == b'>') else { return Err(TableError::Malformed); };
        let end = start + 1 + relative_end;
        let mut name_start = start + 1;
        let closing = bytes.get(name_start) == Some(&b'/');
        if closing { name_start += 1; }
        while bytes.get(name_start).is_some_and(|byte| byte.is_ascii_whitespace()) { name_start += 1; }
        if matches!(bytes.get(name_start), Some(b'!') | Some(b'?')) {
            return Ok(Some(Tag { start, end, closing: false, name: &bytes[name_start..name_start] }));
        }
        let mut name_end = name_start;
        while bytes.get(name_end).is_some_and(|byte| byte.is_ascii_alphanumeric()) { name_end += 1; }
        if name_start == name_end { return Err(TableError::Malformed); }
        return Ok(Some(Tag { start, end, closing, name: &bytes[name_start..name_end] }));
    }
}

fn parse_cell(bytes: &[u8]) -> Result<Cell, TableError> {
    let mut cell = Cell::EMPTY;
    let mut index = 0;
    let mut pending_space = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'<' {
            let end = bytes[index + 1..].iter().position(|value| *value == b'>')
                .map(|offset| index + 1 + offset).ok_or(TableError::Malformed)?;
            index = end + 1;
            continue;
        }
        if byte == b'&' {
            if let Some(relative_end) = bytes[index + 1..].iter().position(|value| *value == b';') {
                let end = index + 1 + relative_end;
                let decoded: Option<&[u8]> = match &bytes[index + 1..end] {
                    b"amp" => Some(b"&"),
                    b"lt" => Some(b"<"),
                    b"gt" => Some(b">"),
                    b"quot" => Some(b"\""),
                    b"apos" | b"#39" | b"#x27" => Some(b"'"),
                    _ => None,
                };
                if let Some(decoded) = decoded {
                    if pending_space {
                        append_cell(&mut cell, b' ')?;
                        pending_space = false;
                    }
                    for &value in decoded { append_cell(&mut cell, value)?; }
                    index = end + 1;
                    continue;
                }
            }
        }
        if byte.is_ascii_whitespace() {
            pending_space = cell.len != 0;
            index += 1;
            continue;
        }
        if byte < 0x20 || byte == 0x7f { return Err(TableError::Malformed); }
        if pending_space {
            append_cell(&mut cell, b' ')?;
            pending_space = false;
        }
        append_cell(&mut cell, byte)?;
        index += 1;
    }
    Ok(cell)
}

fn append_cell(cell: &mut Cell, byte: u8) -> Result<(), TableError> {
    if cell.len == MAX_CELL_BYTES { return Err(TableError::CellTooLarge); }
    cell.bytes[cell.len] = byte;
    cell.len += 1;
    Ok(())
}

fn push(output: &mut [u8], cursor: &mut usize, byte: u8) -> Result<(), TableError> {
    if *cursor == output.len() { return Err(TableError::BufferTooSmall); }
    output[*cursor] = byte;
    *cursor += 1;
    Ok(())
}
