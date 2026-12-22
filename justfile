# Development tasks.
default:
    @just --list

#[ Application ]

# Type-check UI shell and state without building canvas shaders.
check-fast:
    cargo check -p ilo-paint-state -p ilo-paint-shell

# Run unit tests in shell and state.
test-fast:
    cargo test -p ilo-paint-state -p ilo-paint-shell

#[ Documentation ]

# Generate and update all derived documentation across the workspace.
docs:
    tomet export .
    tomet format -i .

# Check that all documents parse, format cleanly, and match export targets.
docs-check:
    tomet check .
    tomet format --check .
    tomet export --check .
    @if [ -f .writ.tmt ] && command -v twrit >/dev/null 2>&1; then \
        twrit check .; \
    fi
