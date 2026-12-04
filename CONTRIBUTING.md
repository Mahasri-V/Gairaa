# Contributing

## Branches

- `main` is the stable branch for reviewed releases.
- `dev` is the shared integration branch for upcoming work.
- Before the first PR targeting `dev`, create and push `dev` from the latest `main` if it does not exist.
- Create short-lived branches from `dev`, using `feature/<name>`, `fix/<name>`, or `ci/<name>` prefixes.
- Open a pull request into `dev` for normal development. Promote releases from `dev` to `main` with a separate pull request.
- Do not commit directly to `main` or `dev`; keep pull requests focused and describe changes and validation.

## Pull request reviews

- Request at least one maintainer review before merging.
- Resolve review conversations and update the pull request after changes.
- Require the relevant GitHub Actions checks to pass before merging.
- Use squash merging for feature and fix pull requests.
- In GitHub branch protection settings, protect `main` and `dev`, require pull requests and passing checks, and disallow force pushes.

## Local checks

From `HR_Data_warehouse/workforce-hr-warehouse/ui/frontend`, run `npm ci`, `npm run lint`, and `npm run build`.

From `HR_Data_warehouse/workforce-hr-warehouse`, install `requirements-ci.txt` and run `python -m pytest -q tests`.
