use aios::workbench::{parse_request, IntentError};

#[test]
fn english_and_chinese_echo_map_to_the_same_capability() {
    let english = parse_request("echo:hello".as_bytes()).unwrap();
    let chinese = parse_request("回显：你好".as_bytes()).unwrap();

    assert_eq!(english.capability_id, "alpha.echo.v1");
    assert_eq!(chinese.capability_id, english.capability_id);
    assert_eq!(chinese.schema_id, english.schema_id);
    assert_eq!(english.payload, b"hello");
    assert_eq!(chinese.payload, "你好".as_bytes());
    assert!(!english.requires_approval);
    assert!(!chinese.requires_approval);
}

#[test]
fn approval_requests_are_marked_for_guest_approval_without_changing_payload() {
    let english = parse_request(b"approve:hello").unwrap();
    let chinese = parse_request("审批：你好".as_bytes()).unwrap();

    assert_eq!(english.payload, b"hello");
    assert_eq!(chinese.payload, "你好".as_bytes());
    assert!(english.requires_approval);
    assert!(chinese.requires_approval);
}

#[test]
fn parser_preserves_payload_bytes_after_the_exact_prefix() {
    let intent = parse_request("echo: hello  ".as_bytes()).unwrap();
    assert_eq!(intent.payload, b" hello  ");
}

#[test]
fn empty_payload_is_rejected() {
    assert_eq!(parse_request(b"echo:"), Err(IntentError::EmptyPayload));
    assert_eq!(parse_request("回显：".as_bytes()), Err(IntentError::EmptyPayload));
}

#[test]
fn invalid_utf8_and_oversized_input_are_rejected() {
    assert_eq!(parse_request(&[0xff]), Err(IntentError::InvalidUtf8));
    let mut request = b"echo:".to_vec();
    request.extend(core::iter::repeat_n(b'a', 252));
    assert_eq!(parse_request(&request), Err(IntentError::TooLong));
}

#[test]
fn unsupported_and_ambiguous_requests_are_rejected() {
    assert_eq!(parse_request(b"open browser"), Err(IntentError::Unsupported));
    assert_eq!(parse_request(b"echo"), Err(IntentError::Ambiguous));
    assert_eq!(parse_request("回显".as_bytes()), Err(IntentError::Ambiguous));
}

