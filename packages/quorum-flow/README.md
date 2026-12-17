# quorum-flow

Flow cytometry data layer for Quorum (GPL-3.0-or-later).

## Export limits

Exports are proven by re-import with FlowKit and exact per-event membership.

- GatingML 2.0 (`export_gatingml`): rectangle, polygon, ellipse, quadrant and boolean gates,
  logicle, asinh and linear transforms, spillover compensation.
- FlowJo workspace (`export_flowjo`) is limited by FlowKit's workspace writer:
  - Supported: rectangle and polygon gates; linear and logicle transforms (written as
    logicle with its parameters, not FlowJo's own biexponential). Re-import membership is
    exact on the fixtures, including a compensated sample.
  - Unsupported, raises `ExportError` naming the gate type: ellipse, quadrant and boolean
    gates (ellipse is not representable in a FlowJo workspace; use GatingML).
  - Unsupported, raises `ExportError`: asinh transforms (mass cytometry), a channel with
    different transforms in different gates, and a compensated gate on a channel outside
    the spillover matrix.
  - The spillover matrix is also copied into each `Sample` element, because FlowKit writes
    it at workspace level only but reads it per sample. Opening the file in FlowJo itself
    has not been tested.
- A compensated tree is exported with the sample's `$SPILLOVER` (or the `spillover`
  argument); with no matrix (for example spectral data marked `already_compensated`) it is
  exported as `uncompensated`.
- Samples loaded with `max_events` cannot be exported to FlowJo (the workspace points at
  the whole file).
