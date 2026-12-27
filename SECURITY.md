# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository, or by email to the maintainer listed on the GitHub profile.

Include what you did, what happened, and what you think the impact is. You will
get an answer as fast as this project is maintained, which is honestly: when the
maintainer sees it.

## What this project does with secrets

- No credentials are committed and none are needed to run the tests.
- Any secret the project reads comes from the environment; the README says which
  variable it is.
- If a secret ever reaches a commit, treat it as compromised: rotate it, then
  clean the history. Deleting the file in a later commit is not enough.
