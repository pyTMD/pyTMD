# Contribution Guidelines

`pyTMD` is an open source project.
We welcome any help in maintaining and developing the software and documentation.
Anyone at *any career stage and with any level of coding experience* can contribute towards the development of `pyTMD`.
Please read our [code of conduct](https://pyTMD.readthedocs.io/en/latest/getting_started/Code-of-Conduct.html) before contributing to `pyTMD` development.
You will be recognized for your work by being listed as one of the [project contributors](https://pyTMD.readthedocs.io/en/latest/project/Contributors.html).

> **Note:**
> If you have found a problem in `pyTMD`, or you would like to suggest an improvement or modification,
> please submit a [GitHub issue](https://github.com/pyTMD/pyTMD/issues) and we will get back to you.

## Ways to Contribute

1) Fixing typographical or coding errors
2) Submitting bug reports or feature requests through the use of [GitHub issues](https://github.com/pyTMD/pyTMD/issues)
3) Improving documentation and testing
4) Sharing use cases and examples (such as [Jupyter Notebooks](https://pyTMD.readthedocs.io/en/latest/user_guide/Examples.html#examples))
5) Providing code for everyone to use
6) Adding model providers to the database

## Requesting a Feature

Check the [project issues tab](https://github.com/pyTMD/pyTMD/issues) to see if the feature has already been suggested.
If not, please submit a new issue describing your requested feature or enhancement.
Please give your feature request both a clear title and description.
Let us know if this is something you would like to contribute to `pyTMD` in your description as well.

## Reporting a Bug

Check the [project issues tab](https://github.com/pyTMD/pyTMD/issues) to see if the problem has already been reported.
If not, *please* submit a new issue so that we are made aware of the problem.
Please provide as much detail as possible when writing the description of your bug report.
Providing information and examples will help us resolve issues faster.

## Contributing Code

We follow a standard Forking Workflow for code changes and additions.
Submitted code goes through the pull request process for [continuous integration (CI) testing](https://pyTMD.readthedocs.io/en/latest/project/Testing.html#ci-testing) and comments.

### General Guidelines

- Make each pull request as small and simple as possible
- [Commit messages should be clear and describe the changes](#semantic-commit-messages)
- Larger changes should be broken down into their basic components and integrated separately
- Bug fixes should be their own pull requests with an associated [GitHub issue](https://github.com/pyTMD/pyTMD/issues)
- Write a descriptive pull request message with a clear title
- Be patient as reviews of pull requests take time

### Steps to Contribute

1) Fork the repository to your personal GitHub account by clicking the "Fork" button on the project [main page](https://github.com/pyTMD/pyTMD).  This creates your own server-side copy of the repository.
2) Either by cloning to your local system or working in [GitHub Codespaces](https://github.com/features/codespaces), create a work environment to make your changes.
3) Add your fork as the `origin` remote and the original project repository as the `upstream` remote.  While this step isn't necessary, it allows you to keep your fork up to date in the future.
4) Create a new branch to do your work.
5) Make your changes on the new branch and add yourself to the list of project [contributors](https://github.com/pyTMD/pyTMD/blob/main/CONTRIBUTORS.md).
6) Push your work to GitHub under your fork of the project.
7) Submit a [Pull Request](https://github.com/pyTMD/pyTMD/pulls) from your forked branch to the project repository.

### Adding Examples

Examples may be in the form of executable scripts or interactive [Jupyter Notebooks](https://pyTMD.readthedocs.io/en/latest/user_guide/Examples.html#examples).
Fully working (but unrendered) examples should be submitted with the same steps as above.
Many examples can be rendered when the project documentation is built on [Read the Docs](https://about.readthedocs.com/).

### Adding Model Providers

Model providers can be added to their respective [JSON files](https://github.com/pyTMD/pyTMD/tree/main/providers).
The main database can then be updated by running the [merge providers](https://github.com/pyTMD/pyTMD/blob/main/providers/_providers_to_database.py) script.

### Semantic Commit Messages

Please follow the [Conventional Commits](https://www.conventionalcommits.org/) specification for your commit messages to help organize the pull requests:

```bash
<type>: <subject>

[optional message body]
```

where `<type>` is one of the following:

- `feat`: adding new features or programs
- `fix`: fixing bugs or problems
- `docs`: changing the documentation
- `style`: changing the line order or adding comments
- `refactor`: changing the names of variables or programs
- `ci`: changing the [continuous integration](https://pyTMD.readthedocs.io/en/latest/project/Testing.html#ci-testing) configuration files or scripts
- `test`: adding or updating [continuous integration tests](https://pyTMD.readthedocs.io/en/latest/project/Testing.html#ci-testing)
