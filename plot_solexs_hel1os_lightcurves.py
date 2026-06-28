from pathlib import Path

import pandas as pd
from astropy.io import fits
from astropy.time import Time
from plotly.subplots import make_subplots
import plotly.graph_objects as go


def _astype_native(arr):
    """Return an ndarray with native byte order for pandas compatibility."""
    arr = arr.astype(arr.dtype.newbyteorder("="))
    return arr


def load_solexs_lightcurve(path: Path) -> pd.DataFrame:
    """Read SoLEXS light curve FITS and return a pandas DataFrame."""
    with fits.open(path) as hdul:
        lc = hdul[1].data
        df = pd.DataFrame({
            "TIME": _astype_native(lc["TIME"]),
            "COUNTS": _astype_native(lc["COUNTS"]),
        })

    df = df.dropna(subset=["TIME", "COUNTS"]).reset_index(drop=True)
    df["TIME"] = pd.to_datetime(df["TIME"], unit="s", utc=True)
    return df


def load_hel1os_lightcurve(path: Path) -> pd.DataFrame:
    """Read HEL1OS light curve FITS and return a pandas DataFrame."""
    with fits.open(path) as hdul:
        lc = hdul[1].data
        df = pd.DataFrame({
            "MJD": _astype_native(lc["MJD"]),
            "CTR": _astype_native(lc["CTR"]),
            "STAT_ERR": _astype_native(lc["STAT_ERR"]),
        })

    df = df.dropna(subset=["MJD", "CTR"]).reset_index(drop=True)
    df["TIME"] = Time(df["MJD"].values, format="mjd", scale="utc").to_datetime()
    return df


def make_plot(solexs_df: pd.DataFrame, hel1os_df: pd.DataFrame) -> go.Figure:
    """Create a Plotly figure with two raw light curve panels."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=["SoLEXS Soft X-ray Light Curve", "HEL1OS Hard X-ray Light Curve"],
        vertical_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(
            x=solexs_df["TIME"],
            y=solexs_df["COUNTS"],
            mode="lines+markers",
            name="SoLEXS COUNTS",
            marker=dict(size=4),
            line=dict(width=1.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=hel1os_df["TIME"],
            y=hel1os_df["CTR"],
            mode="lines+markers",
            name="HEL1OS CTR",
            marker=dict(size=4),
            line=dict(width=1.5),
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text="Time (UTC)", row=2, col=1)
    fig.update_yaxes(title_text="Counts", row=1, col=1)
    fig.update_yaxes(title_text="Count Rate", row=2, col=1)

    fig.update_layout(
        title="Aditya-L1 SoLEXS and HEL1OS Raw Light Curves",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )

    return fig


def main() -> None:
    root = Path(__file__).resolve().parent
    data_root = root / "Data"

    solexs_path = (
        data_root
        / "SoLEXS"
        / "SoLEXS-23th"
        / "SDD2"
        / "AL1_SOLEXS_20260623_SDD2_L1.lc.gz"
    )
    hel1os_path = (
        data_root
        / "HEL1OS"
        / "06"
        / "23"
        / "HLS_20260623_000007_43181sec_lev1_V111"
        / "czt"
        / "lightcurve_czt1.fits"
    )
    hel1os_path_1 = (
        data_root
        / "HEL1OS"
        / "06"
        / "23"
        / "HLS_20260623_121027_42566sec_lev1_V111"
        / "czt"
        / "lightcurve_czt1.fits"
    )

    print(f"Loading SoLEXS data from: {solexs_path}")
    print(f"Loading HEL1OS data from: {hel1os_path}")

    solexs_df = load_solexs_lightcurve(solexs_path)
    hel1os_df = pd.concat(
        [
            load_hel1os_lightcurve(hel1os_path),
            load_hel1os_lightcurve(hel1os_path_1),
        ],
        ignore_index=True,
    )
    fig = make_plot(solexs_df, hel1os_df)
    output_html = root / "plot.html"
    fig.write_html(str(output_html), auto_open=False)

    print(f"Plot created and saved to: {output_html}")
    fig.show()


if __name__ == "__main__":
    main()
