# Repository documentation rules

## 1. Purpose

This document defines mandatory, company-wide governance rules for creating, updating, and reviewing documentation across all company-owned repositories. Its canonical location is `docs/DOCUMENTATION_RULES.md`, and it MUST be referenced from [root AGENTS.md](../AGENTS.md) and discoverable from [the repository README](../README.md).

- **Scope of applicability:** These rules MUST apply to every documentation file in a repository, including `README.md`, root and subdirectory `AGENTS.md` files, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and all files under `docs/` (guides, API references, architecture notes, runbooks, tutorials, and Architecture Decision Records).
- **Deterministic compliance:** Every normative directive in this ruleset uses imperative `MUST` or `MUST NOT` semantics. Automated coding agents and human contributors MUST enforce every rule deterministically without treating any requirement as optional advice.
- **Missing-evidence principle:** Every technical claim, command, path, dependency, configuration key, version, and date MUST be verified directly against repository evidence (source code, package manifests, build files, CI configurations, git history, tags, releases, or verified repository documentation). When a fact cannot be derived from repository evidence, the author MUST state the neutral verifiable fact (for example, `No automated test suite is configured.`) or omit the statement entirely; the author MUST NOT guess, extrapolate, or fabricate information.

## 2. Definitions

The following five categories constitute forbidden content across all repository documentation.

### 2.1 Personal name or direct address

Any individual given name, surname, initials, personal username, nickname, personal sign-off, or conversational address aimed at or spoken as a specific person.

- **Examples:** Personal names (`Jordan`, `Alex Taylor`), personal handles (`@jtaylor`), direct personal address (`as you asked`, `your environment`, `per your feedback`), first-person authorship remarks (`I refactored`, `my changes`, `we agreed`), and sign-offs (`Thanks, Sam`).
- **Exclusions:** Generic operational roles (`the maintainer`, `operators`, `contributors`, `the agent`) and imperative procedural instructions (`Run the test suite`) are not direct personal address.

### 2.2 Personal infrastructure, accounts, or tooling

Any reference to non-company-owned accounts, private hardware, personal domains, local workstation paths, or personal workflow tooling.

- **Examples:** Personal GitHub/GitLab/npm/PyPI/Docker Hub/cloud accounts (`github.com/jdoe/service`, personal cloud account IDs), home servers or LAN hostnames (`homelab.local`, `192.168.1.50`), personal domains (`jdoe-dev.example.org`), personal dotfiles or shell aliases (`~/dotfiles`, custom shell wrappers), private trackers or note vaults (personal Notion, Obsidian, or Trello links), and workstation-specific filesystem paths (`/Users/jdoe/code/app`, `C:\Users\jdoe\repo`, `/home/alex/work`).

### 2.3 Informal status records

Any ephemeral work-in-progress tag, conversational reminder, unverified caveat, manual authorship timestamp, or progress-diary annotation embedded in repository documentation.

- **Examples:** `WIP`, `Work in progress`, `Draft — do not rely on this`, `Not tested yet`, `Probably works on Linux`, `TODO: ask maintainer`, `FIXME: verify before shipping`, `Last updated by Jordan on 2026-03-14`, dated scratch notes (`2026-03-10: auth mostly working`), and `temporary hack for now`.
- **Exclusions:** Formal lifecycle metadata required by structured document formats (such as `Proposed`, `Accepted`, or `Superseded` in an ADR header) and neutral, verified known-limitation statements are not informal status records.

### 2.4 Agent–requester collaboration history

Any record of interactive prompting sessions, conversational turns, prior tasks executed jointly, or narrative descriptions of how a file or feature was iteratively edited.

- **Examples:** `As discussed`, `Per our previous session`, `Updated as requested`, `In the last prompt we decided`, `The agent migrated this module`, `Changes applied during this review`, `Previously we tried approach A before switching to B`, and inline edit logs inside `README.md`, `AGENTS.md`, or `docs/`.

### 2.5 Sensitive content

Any secret, credential, restricted internal endpoint, customer record, or personally identifiable information (PII) whose presence in documentation or media creates a security, privacy, or compliance exposure.

- **Examples:** API keys, OAuth tokens, JWTs, private keys, database passwords, populated `.env` snippets, connection strings containing credentials, internal-only corporate URLs or intranet hostnames (`admin.corp.internal`, private VPN or staging IPs), customer names, customer emails, production log payloads containing PII, and screenshots or recordings displaying browser bookmarks, OS notifications, local usernames in terminal prompts, email addresses, or live tokens.

## 3. Canonical documentation set and precedence

### 3.1 Mandatory root files

Every company repository MUST contain the following three files at the repository root:

- `README.md`: Primary entry point for human readers (engineers, operators, integrators, and stakeholders).
- `AGENTS.md`: Operational handbook for AI coding agents working in the repository.
- `CHANGELOG.md`: Authoritative chronological record of notable repository changes.

Before creating or editing `README.md`, `AGENTS.md`, `CHANGELOG.md`, or any other documentation file, the agent MUST verify whether all three mandatory root files exist and MUST apply the mandatory creation rules in Section 4 for any missing file before committing other documentation changes.

### 3.2 Supplementary documentation and scope boundaries

- `docs/`: Covered in full by this ruleset. Houses technical guides, architecture specifications, API documentation, runbooks, ADRs, media assets, and `docs/DOCUMENTATION_RULES.md`.
- `CONTRIBUTING.md`: Covered in full by this ruleset. Optional; when present at the repository root, it MUST document verified contribution workflows, review expectations, and links to [root AGENTS.md](../AGENTS.md) and `docs/DOCUMENTATION_RULES.md`.
- `SECURITY.md`: Covered in full by this ruleset. Optional; when present at the repository root or `.github/SECURITY.md`, it MUST specify sanctioned company vulnerability reporting channels and MUST NOT expose personal addresses or internal-only URLs.
- `CODE_OF_CONDUCT.md`: Covered by this ruleset for company attribution, sanitization, and link validity. Upstream community policy text MUST NOT be modified in substance except to populate sanctioned company contact channels.
- `LICENSE` (or `LICENSE.md`): Explicitly scoped out of prose, tone, and style rewriting because license text is a legal instrument. Agents MUST NOT rewrite legal terms; agents MUST only verify that the copyright holder reflects the sanctioned company entity (unless upstream attribution legally requires otherwise) and that `README.md` references the license accurately.

### 3.3 Conflict-resolution precedence

When normative instructions conflict across repository documentation, the following strict precedence order MUST apply:

1. `docs/DOCUMENTATION_RULES.md` (this ruleset)
2. Root `AGENTS.md` (and subdirectory `AGENTS.md` for scope-specific technical directives that do not contradict root `AGENTS.md` or this ruleset)
3. `README.md` and supplementary files under `docs/`

`CHANGELOG.md` is authoritative for **change history only** and MUST NOT override operational, architectural, or documentation rules in `docs/DOCUMENTATION_RULES.md`, `AGENTS.md`, or `README.md`. When a contradiction is identified, the lower-precedence file MUST be updated to align with the higher-precedence document and verified repository behavior.

### 3.4 Commit messages and pull request descriptions

Commit messages and pull request descriptions are explicitly out of scope for the Markdown structure, section ordering, media, and style rules in Sections 4, 5, and 6. However, commit messages and pull request descriptions MUST still comply with sensitive-content prohibitions (Section 2.5), and commit history serves as a primary evidence source for `CHANGELOG.md` entries.

## 4. Per-file rules

### 4.1 README.md

`README.md` MUST serve as a professional, company-facing entry point that reflects the repository's current verified state.

- **Company repository standards:**
  - `README.md` MUST open with a factual summary of what the software does, its intended users, and its role within the company platform or product portfolio.
  - Every command, version constraint, and configuration example MUST be copy-paste-ready and verified against actual repository manifests, scripts, and CI workflows.
  - `README.md` MUST NOT duplicate exhaustive specifications maintained in `docs/`; it MUST summarize primary workflows and link to deeper documentation.
  - `README.md` MUST NOT contain change logs, task histories, informal status annotations, personal references, or unverified roadmap claims.
- **Required sections and canonical ordering:** Sections MUST appear in the following order. Optional sections MUST be omitted when not applicable and MUST follow these requirements when included.
  1. **Title and overview (Mandatory):** Single H1 project name followed by a 1–3 sentence factual overview.
  2. **Prerequisites (Mandatory when external runtimes, SDKs, services, or system tools are required; omit only if zero external dependencies exist):** Exact versions derived from repository configuration files (for example, `.nvmrc`, `pyproject.toml`, `go.mod`, `Dockerfile`, or CI workflows).
  3. **Installation (Mandatory):** Reproducible steps to clone, install dependencies, and build the project.
  4. **Usage (Mandatory):** Minimal, verified invocation examples covering primary CLI commands, library entry points, or service startup.
  5. **Configuration (Mandatory when environment variables, config files, or flags exist; Optional otherwise):** Structured table or list of keys, types, defaults, and required status verified from code or schemas, using synthetic placeholder values only.
  6. **Documentation (Mandatory):** Structured navigation links to `AGENTS.md`, `CHANGELOG.md`, and primary guides, API docs, architecture notes, and ADRs under `docs/`.
  7. **Troubleshooting (Optional; Mandatory when verified operational failure modes or known limitations exist):** Neutral symptom, cause, and resolution entries without informal status notes.
  8. **Contributing (Mandatory):** Concise contribution instructions linking to `CONTRIBUTING.md` (when present) and `AGENTS.md`.
  9. **License (Mandatory):** License identifier or proprietary notice matching `LICENSE`, linked via relative path (`./LICENSE`) when the file exists.

### 4.2 AGENTS.md

`AGENTS.md` provides machine-actionable engineering instructions for AI coding agents. Its audience is automated agents rather than end users; therefore, its tone MUST be concise, directive, and unambiguous, prioritizing exact commands, directory maps, invariants, and boundaries over product narrative or onboarding prose that belongs in `README.md`.

- **Mandatory creation rule:**
  - Every repository MUST contain an `AGENTS.md` at the repository root. Subdirectory `AGENTS.md` files are optional; when created for a distinct package or service, they MUST add scope-specific operational value and MUST NOT contradict root `AGENTS.md` or this ruleset.
  - If root `AGENTS.md` is missing, the agent MUST create it BEFORE making or committing any other documentation change.
  - Every command, path, dependency, and convention in `AGENTS.md` MUST be derived directly from actual repository artifacts (source files, manifests, task runners, linter configs, CI workflows, and verified docs). Agents MUST NOT invent or guess commands, scripts, paths, or conventions. Where a standard capability does not exist, the agent MUST state that neutral fact explicitly (for example, `No linter is configured.`) or omit the entry.
  - `AGENTS.md` MUST describe the repository strictly as it exists today, never how it came to be. It MUST NOT contain requester names, personal infrastructure, edit logs, or summaries of prior tasks.
- **Required sections:** Root `AGENTS.md` MUST include the following sections:
  1. **Project overview for agents:** Technical summary of languages, runtimes, frameworks, architecture pattern, and primary entry points.
  2. **Build, test, and verification commands:** Exact verified commands for install, build, lint, format, typecheck, unit tests, and integration tests, noting absent tooling neutrally.
  3. **Repository structure:** Concise map of top-level directories, key modules, and configuration files.
  4. **Code style and conventions:** Concrete engineering conventions enforced by tooling or established across the codebase.
  5. **Boundaries and prohibitions:** Explicit `MUST` and `MUST NOT` constraints covering protected files (for example, generated code, migrations, lockfiles, secrets), forbidden shortcuts (such as disabling tests or bypassing linters), and mandatory compliance with `./docs/DOCUMENTATION_RULES.md`.
  6. **Authoritative documentation references:** Relative links to `./docs/DOCUMENTATION_RULES.md`, `./README.md`, `./CHANGELOG.md`, and deep technical documentation under `./docs/`.
- **Consistency with `README.md`:** `AGENTS.md` and `README.md` MUST NOT contain contradictory commands, versions, paths, or behaviors. Shared technical facts MUST be derived from the single authoritative repository configuration (manifests, CI, schemas). Whenever a shared command or prerequisite changes, both files MUST be updated in the same change set, or `AGENTS.md` MUST reference the canonical section while maintaining synchronized agent commands.

### 4.3 CHANGELOG.md

`CHANGELOG.md` is the authoritative, chronological record of notable repository changes.

- **Mandatory creation rule:** Every repository MUST contain a `CHANGELOG.md` at the repository root. If `CHANGELOG.md` is missing, the agent MUST create it BEFORE making or committing any other documentation change.
- **Required format:**
  - `CHANGELOG.md` MUST follow Keep a Changelog conventions and Semantic Versioning (`MAJOR.MINOR.PATCH`).
  - `CHANGELOG.md` MUST open with an `## [Unreleased]` section, followed by released version sections ordered newest-first using the heading format `## [X.Y.Z] - YYYY-MM-DD`.
  - Changes MUST be grouped exclusively under standard category headings as needed: `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, and `### Security`. Empty category subsections MUST be omitted.
  - Every bullet entry MUST use neutral, factual third-person phrasing with no personal attribution or session references.
- **Evidence-only rule:**
  - Every version number, release date, and change entry MUST be traceable to verifiable repository evidence (`git log`, git tags, repository release records, merge commits, or verified existing documentation).
  - Agents MUST NOT invent, estimate, or guess versions, dates, or changes. Any version, date, or change unsupported by evidence MUST be omitted entirely.
  - Agents MUST NOT insert placeholder entries, fabricated version headings, guessed dates, catch-all notes (such as `Initial changelog` or `Initial release` when no matching tag or commit exists), or retrospective backfills beyond what repository evidence directly proves.
  - When no verified release history exists, a sparse `CHANGELOG.md` containing only the standard header and an empty `## [Unreleased]` section is correct and MUST be used rather than inventing history.
- **Single destination for change history:**
  - `CHANGELOG.md` is the ONLY permitted location in repository documentation for records of past changes, completed tasks, and sanitized summaries of prior engineering or agent-assisted work.
  - Any change log, edit history, task record, or agent–requester collaboration note discovered in `README.md`, `AGENTS.md`, or `docs/` MUST be processed as follows: verifiable, repository-significant changes MUST be rewritten as neutral factual entries in `CHANGELOG.md` under the appropriate section, and all history MUST be removed from the source file; unverifiable or purely conversational remarks MUST be deleted without migration.

### 4.4 Other repository documentation

All supplementary documentation files (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and every file under `docs/`) MUST satisfy all tone, evidence, style, media, and sanitization rules in this document.

- Each file under `docs/` MUST focus on a single clear topic, begin with one H1 title, and open with a concise factual overview.
- Architecture Decision Records MUST reside in `docs/adr/` (or the repository's existing documented ADR directory), use zero-padded sequential filenames (for example, `0001-use-postgresql.md`), and record technical context, decision, and consequences neutrally without personal attribution.
- Every file under `docs/` MUST link back to `README.md` (or a documentation index linked from `README.md`) via relative paths so no orphaned documentation files exist.

## 5. Images, media, and cross-referencing

### 5.1 Images and media

- **Storage and naming:** Local images and media assets MUST be stored in `docs/assets/` (or an existing repository media directory such as `docs/images/`; agents MUST NOT introduce a second competing media directory). Filenames MUST be descriptive, lowercase, and hyphen-separated (`kebab-case`, for example, `docs/assets/auth-sequence.svg`); default OS screenshot names MUST NOT be committed.
- **Formats and sizing:** Diagrams MUST use `.svg` or text-based Mermaid definitions whenever practical. Raster screenshots MUST use compressed `.png` or `.webp`, MUST be cropped tightly to the relevant region (maximum recommended width 1600 px), and MUST NOT exceed 500 KB per file (or 1 MB for dense full-screen UI captures).
- **Referencing, alt text, and captions:** Local media MUST be referenced with relative paths (for example, `./docs/assets/auth-sequence.svg` from root or `./assets/auth-sequence.svg` from `docs/`). Hotlinking to personal image hosts, chat attachments, or unapproved external CDNs is prohibited. Every image MUST include meaningful `alt` text describing the visual content; generic labels (`image`, `screenshot`, `diagram`) MUST NOT be used. Every explanatory diagram or screenshot MUST include a concise italic caption immediately below it (for example, `*Figure 1: Token validation flow between gateway and auth service.*`) or an adjacent explanatory sentence.
- **Sanitization:** Every screenshot or recording MUST be inspected prior to commit to verify the absence of sensitive content (Section 2.5).

### 5.2 Cross-referencing

- `README.md` MUST act as the root navigation index linking via relative paths to `AGENTS.md`, `CHANGELOG.md`, `CONTRIBUTING.md` (if present), `SECURITY.md` (if present), `LICENSE` (if present), and all primary guides, API docs, architecture specs, and ADR indexes under `docs/`.
- `AGENTS.md` MUST link via relative paths to `docs/DOCUMENTATION_RULES.md`, `README.md`, `CHANGELOG.md`, and technical documents under `docs/` required for safe code modification.
- Every document under `docs/` MUST link back to `README.md` (or an index file linked from `README.md`) and cross-link related architecture notes, guides, or ADRs via relative paths.
- Orphaned files in `docs/` that are unreachable from `README.md` (directly or through a linked index) MUST NOT exist. All relative file links and heading anchors MUST be verified before commit.

## 6. Style conventions

- **Heading case and depth:** Every documentation file MUST contain exactly one H1 (`#`) heading at the top. Headings MUST NOT skip levels (for example, `##` directly to `####`), and heading depth MUST NOT exceed H4 (`####`). Headings MUST use sentence case (capitalizing only the first word, proper nouns, acronyms, and exact filenames or code identifiers), except where an external standard defines fixed labels (such as Keep a Changelog category headings).
- **English variant:** All documentation MUST use American English spelling consistently (for example, `behavior`, `organization`, `sanitization`, `standardize`, `labeled`, `license`).
- **Badges and emoji policy:** Emoji and decorative Unicode pictographs MUST NOT appear anywhere in repository documentation (including headings, prose, lists, tables, and checklists). Status badges MUST appear only in `README.md`, MUST represent verifiable automated metrics from sanctioned company endpoints (such as CI status, release version, or license), and MUST NOT appear in `AGENTS.md`, `CHANGELOG.md`, or `docs/`.
- **Descriptive link text:** Every hyperlink MUST use descriptive anchor text identifying the destination (for example, `[the repository changelog](../CHANGELOG.md)`). Non-descriptive anchor text (`click here`, `here`, `this link`, `read more`) and bare pasted URLs in prose MUST NOT be used (except inside `CHANGELOG.md` reference link definitions or fenced code blocks).
- **Relative vs. absolute links:** Links to files, anchors, and media within the same repository MUST use relative paths; absolute repository URLs (such as host web URLs pointing to the default branch) MUST NOT be used for intra-repository links. External links MUST use absolute `https://` URLs unless the external destination strictly lacks HTTPS support.
- **Whitespace and trailing newline:** Every documentation file MUST end with exactly one trailing newline (`\n`) and MUST NOT contain trailing whitespace at the end of any line.
- **Code blocks and shell examples:** Every fenced code block MUST declare an explicit language identifier (for example, `bash`, `json`, `markdown`, `yaml`, `text`). Shell commands MUST NOT include workstation-specific prompts (such as `user@host:~/dir$`).
- **Ban on "last updated" lines:** Documentation files MUST NOT include `Last updated`, `Last modified`, `Updated on`, `Author`, or manual review-date lines. Git history is authoritative for file modification timestamps, and `CHANGELOG.md` is authoritative for release dates. Explicit exceptions apply solely to verified release dates in `CHANGELOG.md` headings and formal `Date` fields in structured ADR headers.

## 7. Forbidden content and sanitization

### 7.1 Mandatory tone

All documentation across the entire repository (`README.md`, `AGENTS.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `docs/`) MUST maintain a neutral, objective, third-person, company-appropriate tone. Direct address to individuals, personal pronouns referring to authors or agent–user pairs (`I`, `me`, `my`, `we`, `our`), casual commentary, and conversational filler MUST NOT appear. Imperative verbs in procedural instructions (`Install dependencies`, `Verify configuration`) are permitted.

### 7.2 Sanitization rules

When forbidden content is encountered in drafts or existing documentation, the author MUST apply the following mandatory replacements:

- **Personal name or direct address:** Remove completely; rewrite in neutral third-person prose, using a generic role (`the maintainer`, `operators`) or the sanctioned company name where attribution is required.
- **Personal infrastructure, accounts, or tooling:** Replace with the sanctioned company or project equivalent (official organization URL, company registry, relative path, or generic variable such as `<ORG>` or `$REPO_ROOT`), or remove entirely if no sanctioned equivalent exists.
- **Informal status records:** Replace with a neutral, verified known-limitation statement if documenting real current behavior, or transfer the tracking item to the sanctioned project issue tracker and delete the remark from the documentation.
- **Agent–requester collaboration history:** Remove from `README.md`, `AGENTS.md`, and `docs/`. If the note reflects a verifiable, repository-significant change, move a sanitized, neutral factual entry into `CHANGELOG.md` under the appropriate category; otherwise delete it completely.
- **Sensitive content:** Remove immediately. Replace secrets and credentials with clearly synthetic placeholders (`<API_KEY>`, `EXAMPLE_TOKEN_ONLY`), replace internal-only endpoints with sanctioned public URLs or RFC 2606 placeholders (`https://api.example.com`), delete and regenerate exposed screenshots, and trigger credential rotation per `SECURITY.md` if real secrets were ever committed.

### 7.3 Non-compliant and compliant examples

The non-compliant examples below contain synthetic placeholders strictly for illustration.

#### 7.3.1 Personal name or direct address

Non-compliant (`README.md`):

```markdown
Hi Jordan, I updated the deployment guide as you asked. Ping Alex if you run into issues.
```

Compliant (`README.md`):

```markdown
For deployment procedures, see the [deployment guide](./docs/deployment.md). Report operational issues through the project issue tracker.
```

#### 7.3.2 Personal infrastructure, accounts, or tooling

Non-compliant (`README.md`):

```markdown
Clone from `https://github.com/jdoe/billing-api` into `/Users/jdoe/workspace/billing-api` and run my `~/dotfiles/scripts/up.sh` helper against `db.homelab.local`.
```

Compliant (`README.md`):

```markdown
Clone the repository from the company Git organization and start local dependencies from the repository root using `docker compose up -d`.
```

#### 7.3.3 Informal status records

Non-compliant (`docs/webhooks.md`):

```markdown
WIP — retry backoff is not tested yet. TODO: ask maintainer if 5 retries is enough.
Last updated by Jordan on 2026-04-02.
```

Compliant (`docs/webhooks.md`):

```markdown
Webhook delivery retries use exponential backoff up to five attempts. Automated integration tests for retry backoff are not yet configured.
```

#### 7.3.4 Agent–requester collaboration history

Non-compliant (`AGENTS.md`):

```markdown
As discussed in our last session, we refactored the auth middleware to use RS256 and cleaned up the old tests.
```

Compliant (`AGENTS.md` — describes current state only):

```markdown
Authentication middleware validates JWT signatures using `RS256` keys configured in `src/auth/verifier.ts`.
```

Compliant (`CHANGELOG.md` — single destination for verifiable change history):

```markdown
## [Unreleased]

### Changed

- Updated authentication middleware to validate JWT signatures with RS256 keys.
```

#### 7.3.5 Sensitive content

Non-compliant (`README.md`):

```bash
export BILLING_API_KEY=“sk_live_00000000000000000000...”
curl https://billing-staging.corp.internal/v1/invoices
```

Compliant (`README.md`):

```bash
export BILLING_API_KEY="<BILLING_API_KEY>”
curl https://api.example.com/v1/invoices
```

### 7.4 Remediation of existing violations

- **Sensitive content (immediate pass):** Any existing sensitive content discovered in documentation or media MUST be remediated immediately in a dedicated cleanup pass—never deferred—and exposed credentials MUST be escalated for rotation according to `SECURITY.md`.
- **Non-sensitive violations (next-touch and dedicated sweep):** When modifying a file containing pre-existing non-sensitive violations, the agent MUST remediate all violations in that file on that touch. When onboarding a repository to this ruleset or auditing untouched files across a repository, the agent MUST remediate existing violations in a single dedicated cleanup pass rather than mixing cleanup across unrelated feature branches.
- **Separate remediation commit:** Remediation of pre-existing documentation violations MUST be committed in a separate commit isolated from functional code changes or new feature documentation (for example, `docs: remediate documentation compliance violations`) so history remains cleanly auditable. Creation commits for missing mandatory root files (`AGENTS.md`, `CHANGELOG.md`) MUST likewise remain separate from unrelated edits.

## 8. Pre-creation and pre-commit checklists

### 8.1 Mandatory pre-flight existence gate

Before creating or editing `README.md`, `AGENTS.md`, `CHANGELOG.md`, or any file under `docs/`, the agent MUST complete this gate:

- [ ] Inspect the repository root to verify whether `README.md`, `AGENTS.md`, and `CHANGELOG.md` all exist.
- [ ] If root `AGENTS.md` is missing, execute Section 8.3 (creation path) before making or committing any other documentation change.
- [ ] If root `CHANGELOG.md` is missing, execute Section 8.4 (creation path) before making or committing any other documentation change.
- [ ] If root `README.md` is missing, execute Section 8.2 (creation path) before making or committing any other documentation change.

### 8.2 README.md checklists

Pre-creation and pre-edit checklist:

- [ ] Confirm Section 8.1 pre-flight gate is satisfied.
- [ ] Inspect manifests, build files, schemas, and CI workflows to gather verified prerequisites, install steps, usage examples, and configuration keys.
- [ ] Inventory existing root docs (`AGENTS.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE`) and `docs/` files for cross-linking.
- [ ] Identify any existing change logs, collaboration notes, or informal status records in `README.md` requiring migration to `CHANGELOG.md` or removal.

Pre-commit checklist:

- [ ] Verify required sections appear in canonical order (Section 4.1) and optional sections are omitted where not applicable.
- [ ] Verify every command, version, path, and configuration key is supported by repository evidence (no guessed facts).
- [ ] Verify `README.md` does not contradict `AGENTS.md` or `docs/DOCUMENTATION_RULES.md`.
- [ ] Verify relative links exist to `AGENTS.md`, `CHANGELOG.md`, `LICENSE` (if present), and primary `docs/` files, with zero broken links.
- [ ] Verify zero forbidden content (Sections 2 and 7), zero emoji, sanctioned badges only, neutral tone, American English, descriptive link text, explicit code-block languages, no "last updated" lines, and a single trailing newline.
- [ ] Verify pre-existing violation remediation is isolated in a separate commit if applicable (Section 7.4).

### 8.3 AGENTS.md checklists

Pre-creation and missing-`AGENTS.md` creation path checklist:

- [ ] Confirm whether root `AGENTS.md` exists; if missing, halt all other documentation edits and create root `AGENTS.md` first.
- [ ] Inspect actual source files, package manifests, Makefiles/task runners, linter/formatter configs, CI pipelines, and verified docs to extract real commands, structure, and conventions.
- [ ] For any missing capability (such as no test suite or linter), record the neutral verifiable fact or omit it—do not invent commands or conventions.
- [ ] If creating a subdirectory `AGENTS.md`, confirm it adds distinct scope-specific value and does not contradict root `AGENTS.md` or this ruleset.

Pre-commit checklist:

- [ ] Verify all six required sections are present (Section 4.2) and written in concise, directive agent-focused prose.
- [ ] Verify every command, path, and convention matches actual repository evidence and stays synchronized with `README.md`.
- [ ] Verify `AGENTS.md` explicitly links to `./docs/DOCUMENTATION_RULES.md`, `./README.md`, `./CHANGELOG.md`, and relevant `docs/` references.
- [ ] Verify `AGENTS.md` describes only the repository's current state with zero origin narrative, prior-task summaries, collaboration history, requester names, or personal infrastructure.
- [ ] Verify zero badges, zero emoji, sentence-case headings (depth H1–H4), American English, relative intra-repo links, explicit code-block languages, no "last updated" lines, and a single trailing newline.
- [ ] Verify creation or pre-existing remediation is committed separately from unrelated changes (Section 7.4).

### 8.4 CHANGELOG.md checklists

Pre-creation and missing-`CHANGELOG.md` creation path checklist:

- [ ] Confirm whether root `CHANGELOG.md` exists; if missing, halt all other documentation edits and create root `CHANGELOG.md` first.
- [ ] Inspect verifiable repository evidence (`git log`, git tags, release records, merge commits, verified docs) to establish documented history.
- [ ] Apply the evidence-only rule strictly: omit every version, date, or change lacking direct repository evidence; insert zero placeholders, guessed versions/dates, catch-all notes, or unsupported backfills.
- [ ] If no verified release history exists, initialize `CHANGELOG.md` with only the standard header and an empty `## [Unreleased]` section.
- [ ] Scan `README.md`, `AGENTS.md`, and `docs/` for misplaced change histories, task records, or agent–requester collaboration notes; prepare verifiable changes for sanitized migration into `CHANGELOG.md` and schedule removal from source files.

Pre-commit checklist:

- [ ] Verify Keep a Changelog format with `## [Unreleased]` first, followed by Semantic Versioning headings (`## [X.Y.Z] - YYYY-MM-DD`) ordered newest-first.
- [ ] Verify entries use only standard headings (`Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`) with zero empty category headings.
- [ ] Verify every version, date, and change entry traces directly to repository evidence.
- [ ] Verify all migrated change/collaboration history is sanitized into neutral third-person entries with zero personal attribution AND removed from the originating documentation files.
- [ ] Verify zero badges, zero emoji, zero forbidden content, American English, descriptive link text, and a single trailing newline.
- [ ] Verify creation or remediation commit separation (Section 7.4).

### 8.5 General documentation checklists

Applies to `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and all files under `docs/`.

Pre-creation and pre-edit checklist:

- [ ] Confirm Section 8.1 pre-flight gate is satisfied (all three mandatory root files exist).
- [ ] Verify no existing document already covers the same topic and confirm the target path follows repository conventions (`docs/`, `docs/adr/`, `docs/assets/`).
- [ ] Verify every technical detail, command, and configuration fact against repository evidence (apply the missing-evidence principle where facts are absent).

Pre-commit checklist:

- [ ] Verify the file has one H1 title, sentence-case headings without skipped levels (max H4), and a single clear topic.
- [ ] Verify the file links back to `README.md` (or a linked index) via relative paths and is linked from `README.md` or a linked index (no orphan files).
- [ ] Verify zero misplaced change logs or collaboration history (migrate verifiable entries to `CHANGELOG.md` and remove from this file).
- [ ] Verify all local images reside in the repository media directory with `kebab-case` names, compliant file sizes, relative paths, descriptive alt text, captions, and zero sensitive content.
- [ ] Verify zero forbidden content, neutral third-person tone, American English, zero badges/emoji, descriptive link text, relative intra-repo links, explicit code-block languages, no "last updated" lines, and a single trailing newline.
- [ ] Verify pre-existing remediation is committed separately if applicable (Section 7.4).

## 9. Acceptance criteria

A documentation artifact or repository documentation change satisfies this ruleset only when all of the following criteria hold:

1. **Deterministic governance:** Normative directives are expressed unambiguously using `MUST` and `MUST NOT` without conflicting guidance.
2. **Canonical structure and precedence:** Mandatory root files (`README.md`, `AGENTS.md`, `CHANGELOG.md`), supplementary scope boundaries, and conflict-resolution precedence (`docs/DOCUMENTATION_RULES.md` > `AGENTS.md` > `README.md`, with `CHANGELOG.md` authoritative for change history only) are maintained without contradiction.
3. **Complete per-file coverage:** Per-file rules and separate pre-creation and pre-commit checklists govern `README.md`, `AGENTS.md`, `CHANGELOG.md`, and general repository documentation, and all applicable checklists in Section 8 are verified before commit.
4. **Evidence integrity:** Every factual claim, command, path, version, and date is traceable to verifiable repository evidence, neutrally noted as unconfigured, or omitted—never invented.
5. **Forbidden content elimination:** All five forbidden categories (personal names or direct address, personal infrastructure/accounts/tooling, informal status records, agent–requester collaboration history, and sensitive content) are absent from documentation and media, with any illustrative non-compliant patterns in governance specs strictly isolated as labeled synthetic examples paired with compliant replacements.
6. **Single history destination:** Change history and sanitized summaries of prior verifiable work reside exclusively in `CHANGELOG.md` and never in `README.md`, `AGENTS.md`, or `docs/`.
7. **Style, media, and link conformance:** All files conform to Section 5 and Section 6 (single H1, sentence-case headings up to H4 without skipped levels, American English, zero emojis, descriptive link text, relative intra-repository paths, explicit code-block languages, no "last updated" lines, verified media hygiene, and a single trailing newline with zero trailing whitespace).
8. **Compliant remediation:** Pre-existing violations are remediated according to Section 7.4 with sensitive content addressed immediately and remediation commits isolated from functional changes.
