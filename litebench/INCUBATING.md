# litebench is incubating here

`litebench/` is a **self-contained, vendored project** living inside bumblebee
for now so it is available as working context. It has its own `pyproject.toml`,
`tests/`, and `docs/`, and the core imports only the stdlib — nothing in
bumblebee depends on it and it depends on nothing in bumblebee.

It is slated to be **extracted into its own dedicated repository** later. To
lift it out cleanly:

```bash
git subtree split --prefix=litebench -b litebench-extract
# or simply: cp -r litebench /path/to/new/repo && cd new/repo && git init
```

Run its tests from this directory without installing anything:

```bash
cd litebench && python tests/_runner.py
```

See `litebench/README.md` and `litebench/docs/design.md` for the design.
