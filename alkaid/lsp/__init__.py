"""Language Server Protocol support: local stdio servers, never networked.

Every LSP server this package drives is a child process of the agent
process itself, started from packages installed in the project's own
virtual environment (the language server ships as a PyPI wheel that
bundles both its JavaScript bundle and the Node runtime that runs it).
Nothing in this package opens a network connection or downloads anything
at runtime.

The package is layered in three pieces, each depending only on the ones
above it in this list:

- ``jsonrpc`` turns JSON messages into Content-Length framed bytes and
  bytes back into messages; it is pure and knows nothing of processes.
- ``client`` owns exactly one server process: framing, the initialize
  handshake, request/response correlation, notification dispatch, and
  the shutdown/exit/kill lifecycle.
- ``manager`` keeps the documents of one workspace synchronized with
  what the server believes, caches the diagnostics the server pushes,
  and converts between Python string positions and the protocol's
  UTF-16 code unit positions; a module-level pool keeps one manager per
  workspace and recycles idle ones.
"""
