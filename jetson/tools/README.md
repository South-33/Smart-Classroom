# Jetson operational probes

These scripts are repeatable diagnostics for the Jetson service stack. Run them
from the repository root (for example, `bash jetson/tools/soak_probe.sh`) so
their relative paths and virtual environment resolve consistently.

Machine-specific SSH settings, generated production configuration, and local
environment snapshots stay in ignored `.codex/`; reusable commands do not.
