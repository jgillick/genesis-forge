# Contributing to Genesis Forge

Thanks for wanting to help! Bug reports, docs fixes, new examples, and code are all welcome.

Genesis Forge is currently maintained by one person (hi, I'm Jeremy), so replies might take a day or two.

## Where to go

- **Questions:** Ask in [Q&A](https://github.com/jgillick/genesis-forge/discussions/categories/q-a). No question is too basic.
- **Feature ideas:** Post them in [Ideas](https://github.com/jgillick/genesis-forge/discussions/categories/ideas).
- **Something you made:** I'd love to see it in [Show and tell](https://github.com/jgillick/genesis-forge/discussions/categories/show-and-tell).
- **Bugs:** [Open an issue](https://github.com/jgillick/genesis-forge/issues).

## Reporting a bug

Bugs often depend on the simulator version and the computer, so please include:

- Your `genesis-forge` and `genesis-world` versions (`uv pip list` or `pip list` shows both)
- Your operating system, and whether you're training on a CPU or a GPU (and which one)
- The full error message
- The smallest environment that shows the problem. If you can reproduce it by changing one of the [examples](./examples), even better.

## Before you write code

For a small fix, go ahead and open a pull request.

For anything bigger, like a new manager or a change to an existing API, please post in [Ideas](https://github.com/jgillick/genesis-forge/discussions/categories/ideas) first. It's no fun to spend a weekend on something that overlaps with work in progress or doesn't fit the project, and a quick conversation avoids that.

## Set up the project

You'll need [uv](https://docs.astral.sh/uv/). Fork the repo on GitHub, then clone your fork and install everything:

```bash
git clone https://github.com/<your-username>/genesis-forge.git
cd genesis-forge
uv sync
```

The repo holds three packages:

| Path                              | What it is                                                                                               |
| --------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `packages/genesis-forge/`         | The training framework.                                                                                  |
| `packages/genesis-forge-runtime/` | The code that runs on the robot. It only depends on numpy, so please don't import torch or Genesis here. |
| `packages/genesis-forge-studio/`  | The studio, an app to build, train, and watch environments. Its frontend is React and TypeScript.        |

[CLAUDE.md](./CLAUDE.md) covers the architecture and code conventions. It's written for AI tools, but it's a good overview for people too. Read it before adding a manager or an MDP function (a reward, termination, observation, or event).

## Test your change

Run the linter and the tests. They don't need a GPU, and they also run on your pull request:

```bash
uv run just lint
uv run just test
```

Format the Python files you changed:

```bash
uv run ruff format path/to/your_file.py
```

The tests use a fake environment, so they won't catch a problem that only shows up in the simulator. If your change affects training, also run an example or two that use it. This trains the `basic` and `contacts` examples for one iteration on the CPU, using the code in your checkout:

```bash
uv run just smoke basic contacts
```

Leave off the names to run every example.

If you fix a bug or add a feature, please add a test for it. They live in each package's `tests/` folder.

If you changed the studio's frontend, run its checks too. They cover the types, linting, formatting, and tests, and you'll need [Node.js](https://nodejs.org) 22.13 or newer:

```bash
uv run just studio-check
```

The [studio's README](./packages/genesis-forge-studio/README.md#developing-the-frontend) explains how to run it while you work on it.

## Update the docs

If you change how something works, update its page in [docs/](./docs) too. This starts a local preview that reloads as you edit:

```bash
uv run just docs-serve
```

If your change breaks existing code, add what people need to change to [UPGRADE.md](./UPGRADE.md).

## Add an example

Copy the closest example in [examples/](./examples) and start from there. A good example teaches one new idea, and has a README that explains what's new. Before adding a robot model, check that its license allows sharing it, and include the license file.

## Open a pull request

- Keep it to one change. Two small pull requests are much easier to review than one big one.
- Say what problem it solves, and how you tested it.
- If it changes how a robot trains or moves, a short video or a tensorboard screenshot helps a lot.
- Leave the version numbers alone. I update those when I make a release.

AI tools are fine to use. Please read and test what they write before you send it, and be ready to answer questions about it.

By contributing, you agree that your work is released under the project's [Apache-2.0 license](./LICENSE).
