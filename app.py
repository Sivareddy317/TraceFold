"""Convenience root entrypoint for Streamlit Cloud / local runs."""
import sys

# Streamlit reruns this entrypoint when a browser reconnects. Re-import the UI
# module each time so a cached import cannot leave the page body empty.
sys.modules.pop("ui.streamlit_app", None)

from ui.streamlit_app import *  # noqa: F401, F403
