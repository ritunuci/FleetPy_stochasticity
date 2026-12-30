"""The reference scenario's network data, as it lands in the repository.

The network files are generated on another machine and copied back here. On 2026-12-30 that copy
brought back a stale `base/crs.info` (`EPSG:32632`, undoing the §2.10 correction), so these tests
check the data itself, wherever it came from:

- `base/crs.info` names the CRS that `base/nodes.csv`'s `pos_x`/`pos_y` are in: converting them
  under it reproduces the nodes' own `lat`/`lon` (§2.10's evidence). A wrong UTM zone moves every
  longitude by a multiple of 6°, far beyond the tolerance.
- Every folder `network_dynamics.csv` lists exists, and its `operator_exp_tt.csv` covers every edge
  of `base/edges.csv` exactly once, with a finite, positive `travel_time`. `load_tt_file` sets each
  listed edge: a missing edge silently keeps its previous travel time, and an edge that is not in
  the network raises when the folder loads, mid-run.

Which network: the one the reference scenario names (`network_name` and `nw_dynamic_f` in
`constant_config_depot_cali_sc_1.csv`).

Line endings are not tested here: `.gitattributes` stores `data/networks/` CSVs and `crs.info` with
LF whatever arrives.

Run just these with:
    python -m unittest tests.test_network_data
"""

import os
import unittest

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCS = os.path.join(REPO, "studies", "example_study", "scenarios")
CONSTANT_CFG = os.path.join(SCS, "constant_config_depot_cali_sc_1.csv")

#: Degrees. §2.10 measured 4.5e-9 (lat) and 6.2e-10 (lon) under the right CRS; 1e-6° is ~0.1 m.
LAT_LON_TOLERANCE_DEG = 1e-6


def crs_max_error_deg(network_dir):
    """(crs text, largest |lat| error, largest |lon| error) from converting the nodes' pos_x/pos_y.

    `crs.info` is read raw, as `NetworkBasic.__init__` reads it into `self.crs`.
    """
    from pyproj import Transformer

    with open(os.path.join(network_dir, "base", "crs.info"), "r") as f:
        crs_text = f.read()
    nodes = pd.read_csv(os.path.join(network_dir, "base", "nodes.csv"))
    transformer = Transformer.from_crs(crs_text, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(nodes["pos_x"].to_numpy(), nodes["pos_y"].to_numpy())
    lat_err = float(np.max(np.abs(lat - nodes["lat"].to_numpy())))
    lon_err = float(np.max(np.abs(lon - nodes["lon"].to_numpy())))
    return crs_text, lat_err, lon_err


def operator_file_problems(network_dir, nw_dynamics_file):
    """Everything wrong with the operator travel-time folders `nw_dynamics_file` lists, as messages."""
    edges = pd.read_csv(os.path.join(network_dir, "base", "edges.csv"), usecols=["from_node", "to_node"])
    edge_set = set(zip(edges["from_node"], edges["to_node"]))
    dynamics = pd.read_csv(os.path.join(network_dir, nw_dynamics_file))
    if dynamics.empty:
        return [f"{nw_dynamics_file} lists no travel-time folder"]
    problems = []
    for sim_time, folder in zip(dynamics["simulation_time"], dynamics["travel_time_folder"]):
        path = os.path.join(network_dir, str(folder), "operator_exp_tt.csv")
        where = f"{sim_time} ({folder})"
        if not os.path.isfile(path):
            problems.append(f"{where}: {path} does not exist")
            continue
        op = pd.read_csv(path)
        missing_cols = {"from_node", "to_node", "travel_time"} - set(op.columns)
        if missing_cols:
            problems.append(f"{where}: no column(s) {sorted(missing_cols)}; columns are {list(op.columns)}")
            continue
        pairs = list(zip(op["from_node"], op["to_node"]))
        listed = set(pairs)
        duplicates = len(pairs) - len(listed)
        missing = edge_set - listed
        extra = listed - edge_set
        tt = pd.to_numeric(op["travel_time"], errors="coerce").to_numpy(dtype=float)
        bad_tt = int(np.sum(~np.isfinite(tt) | (tt <= 0)))
        if duplicates:
            problems.append(f"{where}: {duplicates} duplicate edge row(s)")
        if missing:
            problems.append(f"{where}: {len(missing)} edge(s) of edges.csv missing, e.g. {sorted(missing)[:3]}")
        if extra:
            problems.append(f"{where}: {len(extra)} edge(s) not in edges.csv, e.g. {sorted(extra)[:3]}")
        if bad_tt:
            problems.append(f"{where}: {bad_tt} travel_time value(s) not finite and positive")
    return problems


class TestReferenceNetworkData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cfg = pd.read_csv(CONSTANT_CFG, index_col=0)["Parameter_Value"]
        cls.network_dir = os.path.join(REPO, "data", "networks", str(cfg["network_name"]))
        cls.nw_dynamics_file = str(cfg["nw_dynamic_f"])

    def test_crs_info_reproduces_the_nodes_lat_lon(self):
        crs_text, lat_err, lon_err = crs_max_error_deg(self.network_dir)
        msg = (f"base/crs.info says {crs_text!r}, and converting the nodes' pos_x/pos_y under it misses "
               f"their lat/lon by up to {lat_err:.3g}° (lat) and {lon_err:.3g}° (lon). For example_network "
               f"it must be EPSG:32610 (§2.10); a copy from another machine may have brought back a stale one.")
        self.assertLess(lat_err, LAT_LON_TOLERANCE_DEG, msg)
        self.assertLess(lon_err, LAT_LON_TOLERANCE_DEG, msg)

    def test_every_operator_folder_covers_every_edge_once(self):
        problems = operator_file_problems(self.network_dir, self.nw_dynamics_file)
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
