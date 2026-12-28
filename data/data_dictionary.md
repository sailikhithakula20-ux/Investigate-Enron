# Enron Email Dataset — Data Dictionary

## 1. Raw Extracted Schema (`data/processed/emails_XXXX.parquet`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `message_id` | string | RFC-2822 `Message-ID` header value |
| `date_raw` | string | Original `Date` header string before UTC normalization |
| `from_raw` | string | Original `From` header |
| `to_raw` | string | Original `To` header (comma-separated recipients) |
| `cc_raw` | string | Original `Cc` header |
| `bcc_raw` | string | Original `Bcc` header |
| `subject` | string | Email `Subject` header |
| `body` | string | Extracted plain-text email body (attachments excluded) |
| `mailbox_owner` | string | Top-level folder name under `maildir/` (e.g., `allen-p`) |
| `mailbox_folder` | string | Subfolder path within the employee's mailbox (e.g., `sent_items`) |
| `body_length` | int64 | Character count of extracted body |
| `source_file` | string | Relative path to the original raw email file |

## 2. Cleaned Schema (`data/processed/cleaned/cleaned_emails_XXXX.parquet`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `message_id` | string | Trimmed `Message-ID` |
| `date_utc` | datetime64[ns, UTC] | Parsed and normalized UTC timestamp |
| `year` | int32 | Year extracted from `date_utc` |
| `month` | int32 | Month (1–12) extracted from `date_utc` |
| `day` | int32 | Day of month (1–31) extracted from `date_utc` |
| `hour` | int32 | Hour of day (0–23, UTC) extracted from `date_utc` |
| `from_email` | string | Normalized, lowercase, validated sender email address |
| `to_emails` | list[string] | Normalized list of `To` email addresses |
| `cc_emails` | list[string] | Normalized list of `Cc` email addresses |
| `bcc_emails` | list[string] | Normalized list of `Bcc` email addresses |
| `recipient_count` | int32 | Total unique recipients across `To`, `Cc`, and `Bcc` |
| `subject` | string | Whitespace-normalized subject line |
| `body` | string | Whitespace-normalized body text |
| `body_length` | int64 | Character length of cleaned body |
| `is_duplicate_message_id` | bool | Flag indicating repeated `message_id` across mailboxes/folders |
| `mailbox_owner` | string | Original mailbox owner |
| `mailbox_folder` | string | Original mailbox folder |
| `source_file` | string | Original relative file path |
