# LumenVault Drive Product Guide

> **FICTIONAL SAMPLE DATA.** This product guide describes an invented product
> for demonstrating the DocAnswer assistant.

## Supported Platforms

The desktop sync client runs on Windows 10 or later, macOS 13 or later, and
Ubuntu 22.04 or later. Mobile apps are available for iOS 17 or later and
Android 12 or later. The web app supports the two most recent versions of
Chrome, Firefox, Safari, and Edge.

## File Size Limits

The maximum size of a single file is 50 GB when uploaded with the desktop
client and 5 GB when uploaded through the web app. Files larger than 5 GB are
uploaded in resumable chunks of 64 MB.

## Sync and Selective Sync

Selective Sync lets users choose which folders are downloaded to a computer.
Folders that are not synced remain available in the web app. Smart Sync
placeholders show cloud-only files in the file explorer without using local
disk space; the file downloads when it is opened.

## Version History and File Recovery

Every time a file is saved, LumenVault keeps the previous version. The length
of version history depends on the plan (30 days on Free, 180 days on Plus,
1 year on Business, 10 years on Enterprise). Deleted files go to the Trash
and can be restored for the same period as the plan's version history.

To restore a previous version, open the file in the web app, choose
**Version history**, select a version, and click **Restore**.

## Sharing

- **Sharing links** can be view-only or editable. On Free plans links expire
  after 7 days.
- **Password-protected links** and **custom link expiry** are available on Plus
  and above.
- **Domain-restricted sharing** (only people in your company domain) is a
  Business and Enterprise feature controlled from the admin console.

## Security Features

All files are encrypted in transit with TLS 1.3 and at rest with AES-256.
Two-factor authentication (2FA) supports authenticator apps and hardware
security keys (FIDO2). Business and Enterprise admins can enforce 2FA for
all members.

LumenVault Vaults are encrypted folders where the decryption key never leaves
the user's devices. Because LumenVault cannot read Vault contents, a lost Vault
recovery key cannot be reset by support.

## Integrations

LumenVault Connect integrates with Slack, Microsoft Teams, and Jira. A public
REST API is available on Business and Enterprise plans with a rate limit of
1,000 requests per minute per workspace.

## Error Codes

| Code | Meaning | What to do |
|---|---|---|
| ERR_401_SESSION_EXPIRED | The sign-in session has expired | Sign in again |
| ERR_409_SYNC_CONFLICT | The same file was edited on two devices | Both copies are kept; the newer one is named "conflicted copy" |
| ERR_413_FILE_TOO_LARGE | The file exceeds the size limit for the upload method | Use the desktop client for files up to 50 GB |
| ERR_429_RATE_LIMITED | Too many API requests | Wait 60 seconds and retry with backoff |
| ERR_507_QUOTA_EXCEEDED | The account or workspace is out of storage | Free up space, upgrade, or buy extra storage (Business) |

## Desktop Client Troubleshooting

If the desktop client stops syncing, first check the status page, then pause
and resume sync from the tray icon. If the problem continues, sign out and
sign back in. Logs for support are created from **Settings > Help > Export
diagnostic logs**, which produces a file named lumenvault-diagnostics.zip.
