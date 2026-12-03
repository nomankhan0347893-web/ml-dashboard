"""Shared data loading for the dashboard.

The datasets this dashboard uses are large CSVs that already live in the
mentorship repository. Rather than duplicate them here, the app downloads them
on first use and caches the result for the life of the session.

Local development is still fast: if a copy exists in `data/` next to this file,
that is used and no network call happens.
"""

import io
import os
import urllib.error
import urllib.request

import pandas as pd
import streamlit as st

REPO_RAW_BASE = (
    "https://raw.githubusercontent.com/"
    "nomankhan0347893-web/mentorship-program-devsil/main"
)

_HERE = os.path.dirname(os.path.abspath(__file__))


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def _download(filename):
    """Fetch a file from the source repository and return its bytes."""
    url = f"{REPO_RAW_BASE}/{filename}"
    request = urllib.request.Request(url, headers={"User-Agent": "ml-dashboard"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def load_csv(filename, **read_kwargs):
    """Load a CSV from a local copy if present, otherwise from the source repo.

    Returns a tuple of (dataframe, source_description). On failure both are
    None and the caller is expected to render an error.
    """
    for candidate in (
        os.path.join(_HERE, "data", filename),
        os.path.join(_HERE, filename),
    ):
        if os.path.exists(candidate):
            return pd.read_csv(candidate, **read_kwargs), f"local file `{filename}`"

    try:
        raw = _download(filename)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None, None

    return pd.read_csv(io.BytesIO(raw), **read_kwargs), f"remote `{filename}`"


def show_load_error(filename):
    """Standard error panel when a dataset cannot be loaded."""
    st.error(
        f"Could not load `{filename}`.\n\n"
        "The app looks for it in a local `data/` folder first, then downloads "
        "it from the mentorship repository. If the download failed, check your "
        "network connection, or place a copy of the file in `data/`."
    )
