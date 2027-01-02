# Changelog

Notable changes to this project. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/). Routine dependency updates are left out.

Each entry is kept on one line, since GitHub shows line breaks in release notes.

## [Unreleased]

## [0.2.0] - 2027-01-02

The first release. It lists the changes since December 2026; see the commit history for older ones.

### Changed

- Connection errors, HTTP 429 and 5xx are now retried, using `max_retry_attempts` and `retry_delay`. Other errors, such as 404, fail at once. With the default settings, a server that is down holds up each of its episodes for 10 minutes (#104)
- Downloads time out after 60 seconds without data. Before, a stalled server could block the watcher forever (#104)

### Fixed

- `--initial N` no longer transcribes the whole back catalogue on the second check. Older episodes are saved in the state file as `skipped` (#104)
- Two episodes with the same file name in the URL can no longer get each other's audio (#104)
- Episodes without a title, and `media:content` without a type, no longer cause an error (#104)

[Unreleased]: https://github.com/reuteras/podcast-opml-watcher/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/reuteras/podcast-opml-watcher/releases/tag/v0.2.0
