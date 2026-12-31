"""Convenience root entrypoint for Streamlit Cloud / local runs."""
import sys

# Streamlit reruns this entrypoint when a browser reconnects. Force the UI
# module to execute again instead of reusing Python's cached import, otherwise
# a refresh can leave the page body blank.
sys.modules.pop("ui.streamlit_app", None)

from ui.streamlit_app import *  # noqa: F401, F403
