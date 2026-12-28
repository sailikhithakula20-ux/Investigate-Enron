"""Robust batch email extraction pipeline for the Enron maildir corpus."""

import argparse
from email import policy
from email.parser import BytesParser
from email.message import EmailMessage
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple
from bs4 import BeautifulSoup
from tqdm import tqdm

from src.data.storage import write_parquet_batch
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CONFIG, INTERIM_DIR, PROCESSED_DIR, RAW_MAILDIR

logger = get_logger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def safe_read_bytes(file_path: Path) -> bytes:
    """Read raw bytes from file, handling Windows trailing-dot filenames via \\\\?\\ prefix."""
    try:
        return file_path.read_bytes()
    except FileNotFoundError:
        if os.name == "nt":
            extended = Path(f"\\\\?\\{file_path.resolve()}")
            return extended.read_bytes()
        raise


def _decode_payload(payload: Optional[bytes], charset: Optional[str]) -> str:
    """Decode email payload bytes with fallback encodings."""
    if payload is None:
        return ""
    fallbacks = CONFIG.get("extraction", {}).get(
        "encoding_fallbacks", ["utf-8", "latin-1", "cp1252"]
    )
    encodings = [charset] if charset else []
    encodings.extend(enc for enc in fallbacks if enc and enc != charset)
    for enc in encodings:
        try:
            return payload.decode(enc, errors="strict")
        except (UnicodeDecodeError, LookupError):
            continue
    return payload.decode("utf-8", errors="replace")


def _html_to_text(html_content: str) -> str:
    """Strip HTML tags cleanly using BeautifulSoup with regex fallback."""
    if not html_content:
        return ""
    try:
        soup = BeautifulSoup(html_content, "html.parser")
        return soup.get_text(separator=" ", strip=True)
    except Exception:
        return _HTML_TAG_RE.sub(" ", html_content)


def extract_body(msg: EmailMessage) -> str:
    """Extract plain-text body from an EmailMessage, preferring text/plain and excluding attachments."""
    if not msg.is_multipart():
        disposition = (msg.get_content_disposition() or "").lower()
        if disposition == "attachment":
            return ""
        content_type = (msg.get_content_type() or "text/plain").lower()
        payload = msg.get_payload(decode=True)
        text = _decode_payload(payload, msg.get_content_charset())
        if content_type == "text/html":
            return _html_to_text(text)
        return text

    plain_parts: List[str] = []
    html_parts: List[str] = []

    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = (part.get_content_disposition() or "").lower()
        if disposition == "attachment":
            continue
        content_type = (part.get_content_type() or "").lower()
        if content_type not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True)
        text = _decode_payload(payload, part.get_content_charset())
        if content_type == "text/plain":
            plain_parts.append(text)
        else:
            html_parts.append(text)

    if plain_parts:
        return "\n".join(p for p in plain_parts if p).strip()
    if html_parts:
        return "\n".join(_html_to_text(h) for h in html_parts if h).strip()
    return ""


def _safe_header(msg: EmailMessage, header_name: str) -> str:
    """Safely extract and stringify an email header, returning empty string on failure."""
    try:
        val = msg.get(header_name)
        return str(val).strip() if val is not None else ""
    except Exception:
        return ""


def parse_email_bytes(
    raw_bytes: bytes,
    mailbox_owner: str = "",
    mailbox_folder: str = "",
    source_file: str = "",
) -> Dict[str, Any]:
    """Parse raw email bytes into a structured dictionary."""
    msg = BytesParser(policy=policy.compat32).parsebytes(raw_bytes)
    body = extract_body(msg)
    return {
        "message_id": _safe_header(msg, "Message-ID"),
        "date_raw": _safe_header(msg, "Date"),
        "from_raw": _safe_header(msg, "From"),
        "to_raw": _safe_header(msg, "To"),
        "cc_raw": _safe_header(msg, "Cc"),
        "bcc_raw": _safe_header(msg, "Bcc"),
        "subject": _safe_header(msg, "Subject"),
        "body": body,
        "mailbox_owner": mailbox_owner,
        "mailbox_folder": mailbox_folder,
        "body_length": len(body),
        "source_file": source_file,
    }


def _iter_maildir_files(maildir_path: Path) -> Iterator[Tuple[Path, str, str, str]]:
    """Yield (file_path, mailbox_owner, mailbox_folder, relative_path) recursively."""
    for root, _, files in os.walk(maildir_path):
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            try:
                rel = fpath.relative_to(maildir_path)
            except ValueError:
                rel = fpath
            parts = rel.parts
            owner = parts[0] if len(parts) >= 1 else ""
            folder = "/".join(parts[1:-1]) if len(parts) > 2 else ""
            yield fpath, owner, folder, rel.as_posix()


def run_extraction(
    maildir_path: Path = RAW_MAILDIR,
    output_dir: Path = PROCESSED_DIR,
    stats_dir: Path = INTERIM_DIR,
    batch_size: Optional[int] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Recursively parse emails from maildir_path and save in Parquet batches.

    Returns extraction statistics dictionary.
    """
    if not maildir_path.exists():
        raise FileNotFoundError(f"Maildir path does not exist: {maildir_path}")

    if batch_size is None:
        batch_size = int(CONFIG.get("extraction", {}).get("batch_size", 5000))

    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    batch: List[Dict[str, Any]] = []
    batch_index = 0
    total_scanned = 0
    total_parsed = 0
    total_errors = 0
    errors: List[Dict[str, str]] = []
    output_files: List[str] = []

    iterator = _iter_maildir_files(maildir_path)
    pbar = tqdm(iterator, desc="Extracting emails", unit="msg")

    for fpath, owner, folder, rel_path in pbar:
        if limit is not None and total_scanned >= limit:
            break
        total_scanned += 1
        try:
            raw_bytes = safe_read_bytes(fpath)
            record = parse_email_bytes(
                raw_bytes,
                mailbox_owner=owner,
                mailbox_folder=folder,
                source_file=rel_path,
            )
            batch.append(record)
            total_parsed += 1
        except Exception as exc:
            total_errors += 1
            errors.append({"source_file": rel_path, "error": str(exc)})
            continue

        if len(batch) >= batch_size:
            saved_path = write_parquet_batch(batch, output_dir, batch_index, prefix="emails")
            output_files.append(str(saved_path))
            batch.clear()
            batch_index += 1

    if batch:
        saved_path = write_parquet_batch(batch, output_dir, batch_index, prefix="emails")
        output_files.append(str(saved_path))
        batch.clear()

    stats = {
        "maildir_path": str(maildir_path),
        "total_scanned": total_scanned,
        "total_parsed": total_parsed,
        "total_errors": total_errors,
        "batches_written": len(output_files),
        "batch_size": batch_size,
        "sample_limit": limit,
        "output_files": output_files,
    }
    save_json(stats, stats_dir / "extraction_stats.json")
    save_json(errors[:5000], stats_dir / "extraction_errors.json")
    logger.info(
        "Extraction complete: scanned=%d, parsed=%d, errors=%d, batches=%d",
        total_scanned,
        total_parsed,
        total_errors,
        len(output_files),
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Enron maildir emails to Parquet batches.")
    parser.add_argument("--sample", type=int, default=None, help="Limit number of emails to extract.")
    parser.add_argument("--batch-size", type=int, default=None, help="Records per Parquet batch.")
    args = parser.parse_args()
    run_extraction(batch_size=args.batch_size, limit=args.sample)


if __name__ == "__main__":
    main()
