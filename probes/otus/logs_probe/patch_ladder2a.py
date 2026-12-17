from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")

# imports
old = "from joint_model import structured_scale_parameters  # noqa: E402"
new = """from joint_model import structured_scale_parameters  # noqa: E402

import upsilon_component_response_test as component_test  # noqa: E402

UPSILON_PRIOR_DEFAULT = REPO_ROOT / "data" / "upsilon_prior_continuumReweighted.hdf5"
UPSILON_EDGES = np.arange(9.00, 9.90 + 1e-9, 0.02)"""
assert old in t
t = t.replace(old, new, 1)

# helper functions before main
anchor = "def main() -> int:"
helpers = '''
def upsilon_1s_readout(model, prior_path: Path, device, *, events: int, seed: int) -> dict:
    """Held-out Upsilon 1S Gaussian-equivalent peak (memory 1.69 convention).

    Whole-prior decode, component 0 selected AFTER decoding, binned least-squares
    Gaussian + linear fit on the project's 20 MeV bins; Upsilon never enters training.
    """
    import h5py

    with h5py.File(prior_path, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64)
        component = handle["FDL/component_id"][:]
    if events:
        data, component = data[:events], component[:events]
    data = data.reshape(-1, 2, 4)
    in_signal = component == 0
    torch.manual_seed(int(seed))
    decoded = component_test.decode(model, data, device)
    decoded_mass = component_test.mass_of(decoded)
    signal = decoded_mass[in_signal]
    counts, _ = np.histogram(signal, bins=UPSILON_EDGES)
    fit = component_test.fit_gaussian_plus_line(counts, UPSILON_EDGES)
    cms_sigma = float(component_test.CMS_FIT["1S"]["sigma"])
    return {
        "sigma_gev": float(fit["sigma_gev"]),
        "sigma_over_cms": float(fit["sigma_gev"] / cms_sigma),
        "sigma_mev": float(fit["sigma_gev"] * 1e3),
        "cms_sigma_mev": float(cms_sigma * 1e3),
        "n_signal_events": int(in_signal.sum()),
        "fit_mass_gev": float(fit.get("mass_gev", float("nan"))),
        "robust_half_width_mev": float(component_test.robust_half_width(signal) * 1e3),
    }


'''
t = t.replace(anchor, helpers + anchor, 1)

# args
old = """    parser.add_argument(
        "--output-dir","""
new = """    parser.add_argument("--skip-upsilon", action="store_true",
                        help="skip the held-out Upsilon 1S readout phase")
    parser.add_argument("--upsilon-prior", type=Path, default=UPSILON_PRIOR_DEFAULT)
    parser.add_argument("--upsilon-events", type=int, default=100000,
                        help="cap on whole-prior events for the 1S readout")
    parser.add_argument(
        "--output-dir","""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("part1 ok")
