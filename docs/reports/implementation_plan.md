# Implementation Plan: Publish Architecture Review Report

## Goal Description

Write two portable Markdown documents under `docs/reports/`:
1. [architecture_review.md](./architecture_review.md) — complete read-only architectural and code review of `qaas_engine` with Mermaid diagrams, line citations, empirical findings, and prioritized next steps.
2. [implementation_plan.md](./implementation_plan.md) — repo copy of this finalized implementation plan using portable relative links instead of local `file://` URIs.

Then stage, commit, and push **both** files directly to `origin/main` (`git@github.com:gtsubash/qaas_engine.git`, baseline `7426688`). No source code, tests, models, `.gitignore`, or run artifacts are modified.

## User Review Required

> [!IMPORTANT]
> **Scope Confirmation:** Only `docs/reports/architecture_review.md` and `docs/reports/implementation_plan.md` are created, committed, and pushed directly to `main`. `runs/` remains gitignored in [`.gitignore`](../../.gitignore), and no source files, tests, `pyproject.toml`, `scripts/`, or stray directories are modified or deleted.

> [!WARNING]
> **Remote Push:** Publishes directly to `origin/main`. If SSH authentication fails or `origin/main` has diverged, execution stops and reports the error without force-pushing.

## Open Questions

None — scope (`architecture_review.md` + `implementation_plan.md`), branch (`main`), formatting (Mermaid diagrams, relative repo links, empirical appendices), and `runs/` exclusion are confirmed.

## Proposed Changes

### Documentation Reports

#### [NEW] [architecture_review.md](./architecture_review.md)

Structured Markdown report referencing [sensitivity_contract.md](../contracts/sensitivity_contract.md) and [skill.md](../../.agents/skills/sensitivity-analyzer/skill.md):

1. **Executive Summary & Verification Snapshot** — environment, `unittest` vs missing `pytest`, `yolo11n.onnx` profile, P0/P1/P2 findings table.
2. **What the Implementation Does** — Mermaid `flowchart LR` of `qaas analyze` / `qaas run` and per-run artifact inventory.
3. **How It Does It** — graph augmentation, topology & linearity classification, QDQ tracing, Mermaid `flowchart TD` of the 3-tier matching cascade, policy generation, benchmarking, and reporting.
4. **Concrete Improvement Points** — bugs & semantic correctness, multi-branch/`yolo11n.onnx` fragility & memory, WSL2 benchmark noise, error handling/observability/test gaps, and unused/duplicate/stray files (noting `models/.export_venv/` and `runs/` are already gitignored).
5. **Prioritized Next Steps** — P0 / P1 / P2 action table covering correctness, test tooling, `yolo11n.onnx` readiness, WSL2 hardening, baseline audit, and Hailo DFC isolation.
6. **Appendices** — (A) `runs/chain` fusion regression table, (B) `yolo11n.onnx` op & initializer profile, (C) `sensitivity_contract.md` compliance matrix.

---

#### [NEW] [implementation_plan.md](./implementation_plan.md)

Portable repository copy of the finalized implementation plan with relative links so all references resolve cleanly on GitHub and across machines.

---

### Git Commit & Push

Stage, commit, and push both reports directly on `main`:

```bash
git add docs/reports/architecture_review.md docs/reports/implementation_plan.md
git commit -m "Add architecture review report and implementation plan"
git push origin main
```

- Only those two files are staged (never `git add -A` or `git add -f runs/`).
- No force-push on failure.

## Verification Plan

### Automated Checks
- Verify both files exist and are non-empty, validate every relative markdown link target and `#L...` anchor range via `python3 -B`, check `git status -s`, `git show --stat HEAD`, and confirm `HEAD == origin/main` after push:
  ```bash
  ls -la docs/reports/
  wc -l docs/reports/architecture_review.md docs/reports/implementation_plan.md
  git status -s
  git show --stat HEAD
  git log -n 2 --oneline --decorate
  ```

### Manual Verification
- Confirm Mermaid blocks use valid `flowchart` syntax with quoted special-character labels and no HTML tags, and verify findings match the read-only review.
