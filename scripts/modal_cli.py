"""Thin Modal CLI launcher that honors SSL_CERT_FILE when grpclib runs behind a TLS proxy."""

from __future__ import annotations

import os


def main() -> None:
    ca_file = os.environ.get("SSL_CERT_FILE")
    if ca_file:
        import certifi
        certifi.where = lambda: ca_file

    from modal.__main__ import main as modal_main

    modal_main()


if __name__ == "__main__":
    main()
