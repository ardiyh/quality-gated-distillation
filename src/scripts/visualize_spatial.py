"""
Spatial Visualization for ST-Chronos Datasets.

Generates spatial node visualizations overlaid with maps:
  1. METR-LA:  Sensor nodes on Los Angeles map (lat/long from graph_sensor_locations.csv)
  2. PEMS-BAY: Sensor nodes on Bay Area map (lat/long from graph_sensor_locations_bay.csv)
  3. SDWPF:    Turbine layout on wind farm (relative x/y from turb_locations.csv)
  4. Solar-AL: Force-directed graph layout (no geographic coordinates available)

Each dataset generates:
  - Spatial graph layout (nodes + edges on map/layout)
  - Node-level metric heatmap (color by MAE or mean value)

Usage:
  python visualize_spatial.py --dataset metr-la
  python visualize_spatial.py --dataset sdwpf
  python visualize_spatial.py --dataset all
"""

import os
import sys
import argparse
import numpy as np
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # STC-code/
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "spatial_viz")


def build_dataset_output_dir(output_root, dataset):
    return os.path.join(output_root, dataset)


def build_output_basename(kind, dataset, basemap):
    if basemap == "none":
        return f"{kind}_{dataset}.png"
    return f"{kind}_{dataset}_{basemap}.png"


# =========================================================
# Coordinate Loaders
# =========================================================

def load_metrla_coords():
    """Load METR-LA sensor locations (lat/long)."""
    import pandas as pd
    loc_file = os.path.join(DATA_DIR, "MetrLA", "graph_sensor_locations.csv")
    df = pd.read_csv(loc_file)
    coords = df[['longitude', 'latitude']].values  # [N, 2] as (x=lon, y=lat)
    sensor_ids = df['sensor_id'].values
    return coords, sensor_ids, "METR-LA Traffic Sensors", True  # True = geographic


def load_pemsbay_coords():
    """Load PEMS-BAY sensor locations (lat/long)."""
    import pandas as pd
    loc_file = os.path.join(DATA_DIR, "PEMS-BAY", "graph_sensor_locations_bay.csv")
    if not os.path.exists(loc_file):
        # Try alternative path
        loc_file = os.path.join(DATA_DIR, "PEMS-BAY", "graph_sensor_locations.csv")
    if not os.path.exists(loc_file):
        print(f"  ⚠ PEMS-BAY location file not found, skipping map overlay.")
        return None, None, "PEMS-BAY Traffic Sensors", False
    # The DCRNN PEMS-BAY file does not have a header: sensor_id, latitude, longitude
    df = pd.read_csv(loc_file, header=None, names=["sensor_id", "latitude", "longitude"])
    coords = df[['longitude', 'latitude']].values
    sensor_ids = df['sensor_id'].values
    return coords, sensor_ids, "PEMS-BAY Traffic Sensors", True


def load_sdwpf_coords():
    """Load SDWPF turbine locations (relative x/y)."""
    import pandas as pd
    loc_file = os.path.join(DATA_DIR, "SDWPF", "turb_locations.csv")
    if not os.path.exists(loc_file):
        # Try raw file
        loc_file = os.path.join(DATA_DIR, "SDWPF", "sdwpf_baidukddcup2022_turb_location.csv")
    if not os.path.exists(loc_file):
        print(f"  ⚠ SDWPF location file not found.")
        return None, None, "SDWPF Wind Turbines", False
    df = pd.read_csv(loc_file)
    df.columns = [c.strip().lower() for c in df.columns]
    x_col = [c for c in df.columns if 'x' in c][0]
    y_col = [c for c in df.columns if 'y' in c][0]
    coords = df[[x_col, y_col]].values  # [N, 2]
    turbine_ids = np.arange(len(df))
    return coords, turbine_ids, "SDWPF Wind Farm Layout", False  # not geographic


def load_solar_coords(adj_mx):
    """Generate spring layout for Solar-AL (no geographic coordinates)."""
    try:
        import networkx as nx
    except ImportError:
        os.system(f"{sys.executable} -m pip install networkx")
        import networkx as nx
    
    n = adj_mx.shape[0]
    G = nx.from_numpy_array(adj_mx)
    
    # The default adj_mx has ~4000 edges (>0.9 correlation). 
    # To create a readable layout, we sparsify it for the layout algorithm.
    G_sparse = nx.Graph()
    G_sparse.add_nodes_from(range(n))
    for u, v, d in G.edges(data=True):
        if d['weight'] > 0.94:  # Only top ~10% strongest edges
            G_sparse.add_edge(u, v, weight=d['weight'])
            
    pos = nx.spring_layout(G_sparse, seed=42, k=0.15, iterations=200)
    coords = np.array([pos[i] for i in range(n)])
    node_ids = np.arange(n)
    return coords, node_ids, "Solar-AL Power Plants (Correlation Topology)", False


def load_opsd_coords():
    """Load OPSD country centroids."""
    import pandas as pd
    loc_file = os.path.join(DATA_DIR, "OPSD", "opsd_countries.csv")
    if not os.path.exists(loc_file):
        return None, None, "OPSD Wind Countries", False
    df = pd.read_csv(loc_file)
    coords = df[["lon", "lat"]].values
    node_ids = df["country"].values
    return coords, node_ids, "OPSD-Wind Country Graph", True


def load_generic_spring_coords(dataset, adj_mx):
    """Fallback layout for datasets without geographic coordinates."""
    try:
        import networkx as nx
    except ImportError:
        os.system(f"{sys.executable} -m pip install networkx")
        import networkx as nx

    n = adj_mx.shape[0]
    graph = nx.from_numpy_array(adj_mx)
    pos = nx.spring_layout(graph, seed=42, k=None, iterations=200)
    coords = np.array([pos[i] for i in range(n)])
    node_ids = np.arange(n)
    return coords, node_ids, f"{dataset.upper()} Graph Layout", False


# =========================================================
# Adjacency Loader
# =========================================================

def load_adjacency(dataset):
    """Load adjacency matrix for a dataset."""
    adj_files = {
        "metr-la": os.path.join(DATA_DIR, "MetrLA", "adj_mx.pkl"),
        "pems-bay": os.path.join(DATA_DIR, "PEMS-BAY", "adj_mx_bay.pkl"),
        "solar-al": os.path.join(DATA_DIR, "SolarAl", "adj_mx_solar.pkl"),
        "sdwpf": os.path.join(DATA_DIR, "SDWPF", "adj_mx_sdwpf.pkl"),
        "opsd-wind": os.path.join(DATA_DIR, "OPSD", "adj_mx_opsd.pkl"),
        "acn-ev": os.path.join(DATA_DIR, "ACN-EV", "adj_mx_acn.pkl"),
        "ecl": os.path.join(DATA_DIR, "ECL", "adj_mx_ecl.pkl"),
        "pems03": os.path.join(DATA_DIR, "PEMS03", "adj_mx_pems03.pkl"),
        "pems04": os.path.join(DATA_DIR, "PEMS04", "adj_mx_pems04.pkl"),
    }
    
    adj_path = adj_files.get(dataset)
    if adj_path and os.path.exists(adj_path):
        with open(adj_path, 'rb') as f:
            _, _, adj_mx = pickle.load(f, encoding='latin1')
        return adj_mx
    return None


# =========================================================
# Visualization Functions
# =========================================================

def plot_spatial_graph(coords, adj_mx, title, save_path, 
                       node_values=None, value_label="Value",
                       is_geographic=True, basemap="osm", node_size=30, edge_alpha=0.08,
                       cmap='YlOrRd'):
    """
    Plot spatial graph with nodes and edges.
    
    Args:
        coords: [N, 2] node coordinates (x, y) or (lon, lat)
        adj_mx: [N, N] adjacency matrix
        title: plot title
        save_path: output file path
        node_values: [N] values for coloring nodes (optional)
        value_label: label for colorbar
        is_geographic: if True, try to add map background
        basemap: "osm" (OpenStreetMap), "satellite" (Esri WorldImagery), or None
        node_size: size of node markers
        edge_alpha: transparency of edge lines
        cmap: colormap name
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    x, y = coords[:, 0], coords[:, 1]
    
    # Add map background if geographic
    if is_geographic:
        try:
            import contextily as ctx
            
            # Select provider
            if basemap == "satellite":
                provider = ctx.providers.Esri.WorldImagery
            elif basemap == "osm":
                provider = ctx.providers.OpenStreetMap.Mapnik
            else:
                provider = ctx.providers.CartoDB.Positron
                
            # Create a GeoDataFrame-like extent for contextily
            pad_x = (x.max() - x.min()) * 0.05
            pad_y = (y.max() - y.min()) * 0.05
            ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
            ax.set_ylim(y.min() - pad_y, y.max() + pad_y)
            
            # Determine a safe zoom level to avoid downloading too many tiles
            # For PEMS-BAY (large area), auto zoom can hang. Use zoom=10.
            zoom_level = 10 if "pems-bay" in str(save_path).lower() else "auto"

            ctx.add_basemap(ax, 
                          crs="EPSG:4326",  # WGS84 lat/lon
                          source=provider,
                          zoom=zoom_level,
                          alpha=0.8)
        except ImportError:
            print("  ⚠ contextily not installed. Install with: pip install contextily")
            print("  Generating plot without map background.")
        except Exception as e:
            print(f"  ⚠ Map background failed: {e}")
            print("  Generating plot without map background.")
    
    # Draw edges
    if adj_mx is not None:
        edges = []
        edge_weights = []
        rows, cols = np.nonzero(adj_mx)
        # Only draw upper triangle to avoid double-drawing
        mask = rows < cols
        rows, cols = rows[mask], cols[mask]
        
        for r, c in zip(rows, cols):
            edges.append([(x[r], y[r]), (x[c], y[c])])
            edge_weights.append(adj_mx[r, c])
        
        if edges:
            edge_weights = np.array(edge_weights)
            # Normalize edge alpha by weight
            edge_alphas = edge_alpha * edge_weights / edge_weights.max()
            lc = LineCollection(edges, colors='gray', linewidths=0.5, 
                              alpha=edge_alpha, zorder=1)
            ax.add_collection(lc)
    
    # Draw nodes
    if node_values is not None:
        scatter = ax.scatter(x, y, c=node_values, cmap=cmap, 
                           s=node_size, edgecolors='black', linewidths=0.5,
                           zorder=3, alpha=0.9)
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label(value_label, fontsize=11)
    else:
        ax.scatter(x, y, c='#2980B9', s=node_size, edgecolors='black', 
                  linewidths=0.5, zorder=3, alpha=0.9)
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    
    if is_geographic:
        ax.set_xlabel("Longitude", fontsize=12)
        ax.set_ylabel("Latitude", fontsize=12)
    else:
        ax.set_xlabel("X", fontsize=12)
        ax.set_ylabel("Y", fontsize=12)
    
    ax.grid(True, alpha=0.15, zorder=0)
    
    # Add stats annotation
    n_nodes = len(coords)
    n_edges = (adj_mx > 0).sum() // 2 if adj_mx is not None else 0
    stats_text = f"Nodes: {n_nodes} | Edges: {n_edges}"
    if node_values is not None:
        stats_text += f"\nMean {value_label}: {node_values.mean():.2f}"
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {save_path}")
    plt.close()


def plot_spatial_with_metrics(coords, adj_mx, node_values, title, save_path,
                               value_label="MAE", is_geographic=True, basemap="osm",
                               cmap='RdYlGn_r'):
    """
    Plot nodes colored by a metric (e.g., MAE per node) overlaid on map.
    
    Uses diverging colormap to highlight best/worst performing nodes.
    """
    plot_spatial_graph(
        coords, adj_mx, title, save_path,
        node_values=node_values, value_label=value_label,
        is_geographic=is_geographic, basemap=basemap, node_size=60,
        edge_alpha=0.04, cmap=cmap
    )


# =========================================================
# Dataset Processors
# =========================================================

def process_dataset(dataset, output_dir, basemap="osm"):
    """Generate all visualizations for a dataset."""
    print(f"\n{'='*50}")
    print(f"  {dataset.upper()} (Basemap: {basemap})")
    print(f"{'='*50}")
    
    dataset_output_dir = build_dataset_output_dir(output_dir, dataset)
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    # Load adjacency
    adj_mx = load_adjacency(dataset)
    if adj_mx is None:
        print(f"  ✗ Adjacency matrix not found for {dataset}")
        return False
    
    # Load coordinates
    if dataset == "metr-la":
        coords, ids, title, is_geo = load_metrla_coords()
    elif dataset == "pems-bay":
        coords, ids, title, is_geo = load_pemsbay_coords()
    elif dataset == "sdwpf":
        coords, ids, title, is_geo = load_sdwpf_coords()
    elif dataset == "solar-al":
        coords, ids, title, is_geo = load_solar_coords(adj_mx)
    elif dataset == "opsd-wind":
        coords, ids, title, is_geo = load_opsd_coords()
    elif dataset in {"acn-ev", "ecl", "pems03", "pems04"}:
        coords, ids, title, is_geo = load_generic_spring_coords(dataset, adj_mx)
    else:
        print(f"  ✗ Unknown dataset: {dataset}")
        return False
    
    if coords is None:
        print(f"  ✗ No coordinates available for {dataset}")
        return False
    
    n_nodes = len(coords)
    n_edges = (adj_mx > 0).sum() // 2
    print(f"  Nodes: {n_nodes}, Edges: {n_edges}")
    
    # For Solar-AL, drawing 2000 edges makes it a black hairball. 
    # Filter edges for visualization only.
    draw_adj = adj_mx.copy()
    if dataset == "solar-al":
        draw_adj[draw_adj < 0.94] = 0
        drawn_edges = (draw_adj > 0).sum() // 2
        print(f"  (Solar-AL) Displaying {drawn_edges} strongest edges for clarity")

    # 1. Basic spatial graph
    graph_path = os.path.join(dataset_output_dir, build_output_basename("spatial_graph", dataset, basemap))
    plot_spatial_graph(
        coords, draw_adj, f"{title}\nSpatial Graph Structure",
        graph_path, is_geographic=is_geo, basemap=basemap
    )
    
    # 2. Node degree heatmap
    degree = (adj_mx > 0).sum(axis=1)
    degree_path = os.path.join(dataset_output_dir, build_output_basename("node_degree", dataset, basemap))
    plot_spatial_with_metrics(
        coords, draw_adj, degree, f"{title}\nNode Degrees",
        degree_path, cmap="plasma", is_geographic=is_geo, basemap=basemap
    )
    
    # 3. Try to load and plot mean data values
    try:
        import pandas as pd
        from utils.data_loader import DATASETS
        # Depending on the dataset, finding the h5 file 
        h5_path = os.path.join("data", DATASETS[dataset]["data_subdir"], DATASETS[dataset]["h5_file"])
        if os.path.exists(h5_path):
            try:
                import tables
                f = tables.open_file(h5_path, 'r')
                # Find the block0_values array (may be under /df or /speed etc.)
                data_arr = None
                for node in f.walk_nodes('/', 'Array'):
                    if 'block0_values' in node._v_pathname:
                        data_arr = node.read()
                        break
                f.close()
                if data_arr is None:
                    raise ValueError("No block0_values found in HDF5")
                mean_values = data_arr.mean(axis=0)[:n_nodes]
            except Exception as e_tbl:
                print(f"  ⚠ tables load failed ({e_tbl}), falling back to pandas...")
                df = pd.read_hdf(h5_path)
                mean_values = df.mean().values[:n_nodes]
                
            mean_path = os.path.join(dataset_output_dir, build_output_basename("mean_value", dataset, basemap))
            
            ylabel = {
                "metr-la": "Mean Speed (mph)",
                "pems-bay": "Mean Speed (mph)",
                "solar-al": "Mean Power (MW)",
                "sdwpf": "Mean Power (kW)",
            }.get(dataset, "Mean Value")
            
            plot_spatial_with_metrics(
                coords, adj_mx, mean_values,
                f"{title}\nMean Value per Node",
                mean_path, value_label=ylabel, is_geographic=is_geo, basemap=basemap,
                cmap='viridis'
            )
    except Exception as e:
        print(f"  ⚠ Could not load data for mean-value plot: {e}")
    
    # 4. Try to load per-node MAE from results
    try:
        import json
        results_file = os.path.join(BASE_DIR, "results", f"results-{dataset}.json")
        if not os.path.exists(results_file):
            results_file = os.path.join(BASE_DIR, "results", "results.json")
        
        # Check if per-node MAE is available (would need separate computation)
        # For now, just note it as TODO
        print(f"  ℹ Per-node MAE visualization: requires model inference (see evaluate_all.py)")
    except Exception:
        pass
    
    return True


# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Spatial visualization for ST-Chronos datasets")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["metr-la", "pems-bay", "solar-al", "sdwpf", "opsd-wind", "acn-ev", "ecl", "pems03", "pems04", "all"],
                        help="Dataset to visualize")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR,
                        help="Output directory for visualizations")
    parser.add_argument("--basemap", type=str, default="carto",
                        choices=["osm", "satellite", "carto", "none"],
                        help="Map background style for geographic data")
    args = parser.parse_args()
    
    # Add parent to path for utils import
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    
    print("=" * 60)
    print("ST-Chronos Spatial Visualization Suite")
    print("=" * 60)
    
    if args.dataset == "all":
        datasets = ["metr-la", "pems-bay", "solar-al", "sdwpf", "opsd-wind", "acn-ev", "ecl", "pems03", "pems04"]
    else:
        datasets = [args.dataset]
    
    success_count = 0
    for ds in datasets:
        try:
            if process_dataset(ds, args.output_dir, args.basemap):
                success_count += 1
        except Exception as e:
            print(f"  ✗ Error processing {ds}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"Done! {success_count}/{len(datasets)} datasets visualized.")
    print(f"Output: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
