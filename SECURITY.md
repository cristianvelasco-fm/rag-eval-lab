# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |
| < 0.1   | No        |

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub Security Advisories: open the **Security** tab of this
repository and choose **Report a vulnerability**.

Include a description, the affected version, and a minimal reproduction if you
have one.

## Response expectations

- Acknowledgement within 5 business days.
- An initial assessment within 10 business days.
- Fixes for confirmed issues are released as a patch version and credited in the
  advisory unless you prefer otherwise.

## Scope

In scope:

- SQL injection through search or ingest inputs (query text, index names,
  document ids, titles and text).
- Missing request-size limits that allow denial of service through the API
  (query length, `k`, ingest batch size).
- Container hardening issues, such as the image running as root.
- Known vulnerabilities in pinned dependencies that affect the shipped image.

Out of scope:

- The content of the evaluation dataset.
- Deployments that expose the default `rag:rag` credentials. The credentials in
  `docker-compose.yml` are for local use only; change them and do not publish
  the database or API port on an untrusted network.
- Vulnerabilities in third-party dependencies that do not affect this project
  (report them upstream).
