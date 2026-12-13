# Privacy and public pushes

This public repository keeps private deployment addressing, non-public host
identifiers, credentials, personal contact and identity data, personal records,
and adjacent-project internal state out of new pushes. These details are not
needed to understand, test, or contribute to the project, and publishing them
would create avoidable privacy and security risk.

Documentation, examples, fixtures, and tests should use documentation-only
addresses or explicit placeholders. References to adjacent projects should be
limited to generic integration roles and should not describe their private
architecture, state, or local storage.

The repository already ignores `.env` files. This branch adds no ignore rules
and makes no local-config move: no untracked private file was present to cover,
and no existing ignored local configuration could be verified as preserving an
identical effective runtime value. Tracked coordination and session-report
files are preserved rather than deleted from an active checkout; maintainers
may separately decide to untrack `BRANCHES.md`, `INBOX.md`, and
`CODEX-REPORT*.md` while keeping local ignored copies.

## This scrub

The scrub replaces private references in documentation, comments, fixtures,
and tests with safe placeholders, and removes personal details and non-public
adjacent-project internals from those public-facing materials.

Executable code, service units, build patches, scripts, and effective
deployment configuration are intentionally unchanged from the branch base.
Some tracked runtime material therefore still contains private deployment
references. They remain because changing or removing their effective values
could alter live services. Moving those values is appropriate only after the
runtime already loads an ignored local configuration and the active checkout
has an identical local value.

Repository history before 2026-12-13 was not rewritten. Earlier commits in the
public repository still contain older private references.
