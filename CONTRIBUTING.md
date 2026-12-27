# Contributing

Thanks for looking. This is a small project with a narrow purpose, so the most
useful contribution is usually a reproducible bug report rather than a large
patch.

## Reporting a bug

Open an issue with:

- the command you ran,
- the output you got, and the output you expected,
- your Python version and operating system.

If a number in the README looks wrong, say which one and how you measured it.
Numbers in this repository are meant to be reproducible from a clean clone; a
number that does not reproduce is a bug.

## Sending a change

1. Fork and branch from `main`.
2. Run `make test` before and after your change. If the project has a
   measurement harness, run that too (`make verify` where it exists) and paste
   the before/after line in the pull request.
3. Keep the change small enough to review in one sitting, and do not reformat
   code you did not touch.
4. If you change behaviour, update the README section that describes it and add
   a line to `CHANGELOG.md`.

New dependencies need a reason in the pull request: what they buy, and what it
costs a reader who has to install them.
