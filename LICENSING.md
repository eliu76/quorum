# Licensing

Quorum is a monorepo with three packages under two licenses. The split exists so that
GPL obligations never reach the reusable core.

**quorum-core** (`packages/quorum-core`) is Apache-2.0 (`LICENSE-APACHE`). It is the part
other projects are most likely to reuse, so it stays permissive. It declares no
dependencies and imports nothing from `quorum_flow` or `quorum_spike`; a test enforces this.

**quorum-flow** (`packages/quorum-flow`) is GPL-3.0-or-later (`LICENSE-GPL`). The flow
cytometry data layer is where GPL-licensed ecosystem tools (for example FlowSOM-style
clustering) may later be adopted, so the package is licensed to be compatible with them
from the start. In Phase 0-1 it uses only permissively licensed third-party packages.

**quorum-spike** (`spike`) is GPL-3.0-or-later (`LICENSE-GPL`). The Phase 0 harness imports
`quorum_flow` (for example to inspect datasets), so it inherits that license. It is a
research harness, not a library, and is never imported by `quorum-core`.

Project constraint: no third-party GPL package is imported in Phase 0-1. The GPL packages
here are Quorum's own code only.
