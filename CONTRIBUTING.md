# How to contribute

We'd love to accept your patches and contributions to this project.

> [!IMPORTANT]
> **Discuss your change in an issue before you open a pull request.** As in the
> [main Genkit repository](https://github.com/genkit-ai/genkit/blob/main/CONTRIBUTING.md),
> we automatically close unsolicited pull requests. Before you start work on any
> change, including small fixes:
>
> 1. Find an open issue that covers your change, or
>    [create one](https://github.com/genkit-ai/genkit-python/issues/new) in this
>    repository. Say that you'd like to work on it.
> 2. Wait for a maintainer to reply in the issue, confirm that you can work on
>    it, and agree on the approach.
> 3. Link the issue in your pull request description with a
>    [closing keyword](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue#linking-a-pull-request-to-an-issue-using-a-keyword),
>    for example `Fixes #123`. If the issue and the pull request are in
>    different repositories, add the repository name, as in
>    `Fixes genkit-ai/genkit#123`.
>
> If we closed your pull request, follow these steps and then open a new one.

## Before you begin

### Sign our Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do it again.

Visit <https://cla.developers.google.com/> to see your current agreements or to
sign a new one.

### Review our community guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).

## Contribution process

### Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

## Setup

**Note:** If you want to setup all runtime environments at the same time
(js/go/py), you may want to run the `bin/setup` script. Beware, this script may
break other setup you may already have in your project environment.

Genkit supports JavaScript, Go, and Python. Before contributing in any of these languages, complete these prerequisites:

1. Install Node.js 20 or later using [nvm](https://nodejs.org/en/download)

   > **Note:** Node.js v20 or greater is required. Earlier versions may not work properly.

2. Install the Genkit CLI globally:
   ```bash
   npm install -g genkit-cli
   ```
