# Decisions

Design choices, newest last.

## Phase 0

- Python libraries are pinned to fixed minor versions. They all resolved together, so none
  was stepped down. JavaScript packages are added in Phase 5.
- `make check-claims` and `make demo` exit with an error until they are built.
