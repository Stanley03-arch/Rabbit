# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.4.x   | Yes       |
| < 0.4   | No        |

## Reporting a Vulnerability

Please report security issues privately.

- Prefer opening a **private security advisory** on this repository (GitHub → Security → Advisories → New draft advisory), or
- Email the maintainer at the address listed on the GitHub profile if you cannot use the advisory flow.

Include:

- Affected version / commit
- Clear reproduction steps
- Impact assessment (local only, remote via the HTTP server, etc.)

We aim to acknowledge reports within a few days and to ship fixes promptly for confirmed issues.

## Scope notes

Rabbit is primarily a local inference engine. The optional HTTP server and dashboard are intended for trusted local or private networks. Do not expose them to the public internet without additional authentication and hardening.
