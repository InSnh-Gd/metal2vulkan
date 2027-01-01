# Security Policy

## Scope

This repository maintains the `garnet-v030-runtime` fork of `metal2vulkan` and the `garnet-m2vrt` C11 ABI runtime bridge consumed by Garnet Metal drivers.

Untrusted shader bitcode (`.metallib` / AIR) is parsed and lowered inside strict memory (`Meter`) and deadline budgets. Memory unsafety across the C FFI boundary, unbounded allocation or hang bypasses on malformed bitcode, and out-of-bounds SPIR-V generation are treated as security issues.

## Reporting a Vulnerability

Do not open a public issue for exploitable memory-safety or sandbox-escape bugs. Report vulnerabilities privately through GitHub Security Advisories on this repository or on `InSnh-Gd/GarnetRX`, including a minimal reproduction input and the commit SHA tested.
