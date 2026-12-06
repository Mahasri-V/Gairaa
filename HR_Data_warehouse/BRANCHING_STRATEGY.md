# Branching Strategy

## Branch roles

- main contains stable, verified, production-ready code. Changes enter through reviewed pull requests.
- dev is the integration branch for active development. Features and fixes are developed on short-lived branches and merged into dev through pull requests.
- Feature branch names should describe the work, for example feature/hr-dashboard, feature/snowflake-etl, fix/api-connectivity, or test/hr-data-quality.

## Pull request process

1. Create a feature or fix branch from dev (for the initial repository integration, branch from the latest main because dev is created after the integration is merged).
2. Implement the change and run the applicable checks locally.
3. Push the branch to GitHub and open a pull request targeting dev.
4. Review the code, resolve comments, and verify the required GitHub Actions checks pass.
5. Merge after approval and successful checks.
6. Promote tested dev changes into main with a separate reviewed pull request.

For the initial HR Data Warehouse import, use a feature pull request to main; create dev from the updated main only after that import is merged.

Flow: feature/* -- PR + review + CI --> dev -- release PR + review + CI --> main
