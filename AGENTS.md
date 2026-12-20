# Agents

This repo holds every Zima robot. Each robot is its own self-contained project.

- Nothing new goes in the repo root. The root holds only README.md, AGENTS.md, CLAUDE.md, .gitignore and `assets/` (the README banner and `combine.py`, which builds it). Everything else lives inside a robot folder.
- Each robot lives in `zimaN/`, numbered in order: `zima1/`, `zima2/`, `zima3/`, and a new robot gets the next number.
- Each `zimaN/` keeps its own images in `zimaN/assets/`.
- Robots stay fully separate: a `zimaN/` never imports, references or depends on code or files from another `zimaN/`. If two robots need the same code, copy it.
