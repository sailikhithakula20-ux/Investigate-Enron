"""Unit tests for email parsing (plain, multipart, encodings, attachments, errors)."""

from src.data.parser import parse_email_bytes


def test_parse_simple_email():
    raw = (
        b"Message-ID: <123@enron.com>\r\n"
        b"Date: Mon, 14 May 2001 16:39:00 -0700 (PDT)\r\n"
        b"From: phillip.allen@enron.com\r\n"
        b"To: kenneth.lay@enron.com\r\n"
        b"Subject: Gas Pipeline Update\r\n"
        b"\r\n"
        b"Hello Kenneth, please review the quarterly numbers."
    )
    rec = parse_email_bytes(raw, mailbox_owner="allen-p", mailbox_folder="sent", source_file="allen-p/sent/1.")
    assert rec["message_id"] == "<123@enron.com>"
    assert rec["from_raw"] == "phillip.allen@enron.com"
    assert rec["subject"] == "Gas Pipeline Update"
    assert "quarterly numbers" in rec["body"]
    assert rec["mailbox_owner"] == "allen-p"
    assert rec["body_length"] > 0


def test_parse_multipart_prefers_plain_and_excludes_attachment():
    raw = (
        b"From: a@enron.com\r\n"
        b"To: b@enron.com\r\n"
        b"Subject: Multipart Test\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: multipart/mixed; boundary="BOUNDARY"\r\n'
        b"\r\n"
        b"--BOUNDARY\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"\r\n"
        b"Plain text body here.\r\n"
        b"--BOUNDARY\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"\r\n"
        b"<html><body><p>HTML body here</p></body></html>\r\n"
        b"--BOUNDARY\r\n"
        b'Content-Type: application/octet-stream\r\nContent-Disposition: attachment; filename="secret.bin"\r\n'
        b"\r\n"
        b"BINARYATTACHMENTDATA\r\n"
        b"--BOUNDARY--\r\n"
    )
    rec = parse_email_bytes(raw)
    assert "Plain text body here." in rec["body"]
    assert "BINARYATTACHMENTDATA" not in rec["body"]


def test_parse_missing_headers_graceful():
    raw = b"\r\nJust a body without headers."
    rec = parse_email_bytes(raw)
    assert rec["message_id"] == ""
    assert rec["from_raw"] == ""
    assert "Just a body" in rec["body"]
