import os
import multiprocessing

if hasattr(multiprocessing, 'set_start_method'):
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import networkx as nx

from pipeline_generator import load_csr_matrix, load_vocab, load_target_words
from community_detect import get_community_labels
from resistance_distance import get_resistance_distance
from network_utils import compute_threshold, spring_pos, build_knn_graph, filter_by_degree_centrality

# DATA PREPARATION AND CHECKING

def get_decades_from_data_dir():
    try:
        if not os.path.exists("semantic_network_data"):
            return []
        files = os.listdir("semantic_network_data")
        ppmi_files = [f for f in files if f.startswith("ppmi_") and f.endswith(".npz")]
        decades = [f.replace("ppmi_", "").replace(".npz", "") for f in ppmi_files]
        return sorted(decades, key=lambda x: int(x) if x.isdigit() else x)
    except Exception:
        return []

def check_base_data_available():
    print("Checking base data availability...")
    try:
        if not os.path.exists("semantic_network_data"):
            print("Data directory not found")
            return False, "Data directory not found"

        print("Data directory exists")

        vocab_files = ["wordtoidx.json", "idxtoword.json", "target_words.json"]
        for f in vocab_files:
            if not os.path.exists(f"semantic_network_data/{f}"):
                print(f"Missing vocabulary file: {f}")
                return False, f"Missing {f}"

        print("All vocabulary files found")

        decades = get_decades_from_data_dir()
        if not decades:
            print("No matrix files found")
            return False, "No matrix files found"

        print(f"Found {len(decades)} decade(s) of matrix data: {decades}")

        print("Loading basic data...")
        load_vocab()
        load_csr_matrix("ppmi", decades[0])
        load_csr_matrix("cooc", decades[0])
        load_target_words()

        print("Base data is available and loaded successfully")
        return True, decades
    except Exception as e:
        print(f"Error checking base data: {str(e)}")
        return False, str(e)

def check_community_data_available():
    print("Checking community detection data...")
    try:
        if not os.path.exists("semantic_network_data/community_labels.json"):
            print("Community labels file not found")
            return False, "Community labels file not found"

        print("Community labels file exists")

        decades = get_decades_from_data_dir()
        if not decades:
            print("No base data available for community detection")
            return False, "No base data available"

        labels = get_community_labels(decades[0])
        if not labels:
            print("No community labels found for available decades")
            return False, "No community labels found for available decades"

        return True, "Community detection data available"
    except Exception as e:
        print(f"Error checking community data: {str(e)}")
        return False, str(e)

def check_resistance_data_available():
    print("Checking resistance distance data...")
    try:
        if not os.path.exists("semantic_network_data/resistance_distance.json"):
            print("Resistance distance file not found")
            return False, "Resistance distance file not found"

        print("Resistance distance file exists")

        decades = get_decades_from_data_dir()
        if not decades:
            print("No base data available for resistance distance")
            return False, "No base data available"

        resistance_data = get_resistance_distance(decades[0])
        if not resistance_data:
            print("No resistance distance data found for available decades")
            return False, "No resistance distance data found for available decades"

        return True, "Resistance distance data available"
    except Exception as e:
        print(f"Error checking resistance distance data: {str(e)}")
        return False, str(e)

def trigger_data_generation():
    print("Starting main data generation pipeline...")
    try:
        import multiprocessing
        if hasattr(multiprocessing, 'set_start_method'):
            try:
                multiprocessing.set_start_method('spawn', force=True)
            except RuntimeError:
                pass

        from pipeline_generator import main as run_pipeline
        run_pipeline()
        print("Main data generation pipeline completed successfully")
        return True
    except Exception as e:
        print(f"Error in main pipeline: {e}")
        return False

def trigger_community_generation():
    print("Starting community detection generation...")
    try:
        import multiprocessing
        if hasattr(multiprocessing, 'set_start_method'):
            try:
                multiprocessing.set_start_method('spawn', force=True)
            except RuntimeError:
                pass

        from community_detect import main as run_community_detection
        run_community_detection()
        print("Community detection generation completed successfully")
        return True
    except Exception as e:
        print(f"Error in community detection: {e}")
        return False

def trigger_resistance_generation():
    print("Starting resistance distance generation...")
    try:
        import multiprocessing
        if hasattr(multiprocessing, 'set_start_method'):
            try:
                multiprocessing.set_start_method('spawn', force=True)
            except RuntimeError:
                pass

        from resistance_distance import main as run_resistance_distance
        run_resistance_distance()
        print("Resistance distance generation completed successfully")
        return True
    except Exception as e:
        print(f"Error in resistance distance calculation: {e}")
        return False

def ensure_all_data_ready():
    print("\nEnsuring all required data is ready...")

    base_ready, base_result = check_base_data_available()

    if not base_ready:
        print("Base data not ready, triggering generation...")
        if not trigger_data_generation():
            print("Failed to generate base data")
            return [], []

        base_ready, base_result = check_base_data_available()
        if not base_ready:
            print("Base data still not available after generation attempt")
            return [], []

    decades = base_result if isinstance(base_result, list) else get_decades_from_data_dir()

    try:
        print("Loading target words...")
        target_words_list = load_target_words()
        print(f"Loaded {len(target_words_list)} target words")
    except Exception as e:
        print(f"Error loading target words: {e}")
        target_words_list = []

    community_ready, community_result = check_community_data_available()
    if not community_ready:
        print("Community data not ready, triggering generation...")
        trigger_community_generation()

    resistance_ready, resistance_result = check_resistance_data_available()
    if not resistance_ready:
        print("Resistance data not ready, triggering generation...")
        trigger_resistance_generation()

    print("Data preparation complete!")
    return decades, target_words_list

# Create data directory if it doesn't exist and initialize data
if not os.path.exists("semantic_network_data"):
    print("Creating semantic_network_data directory...")
    os.makedirs("semantic_network_data", exist_ok=True)

print("Initializing dashboard data...")
decades, target_words_list = ensure_all_data_ready()

if not decades:
    print("ERROR: No base data could be generated")
    print("Please check your XML data files and try again.")
elif not target_words_list:
    print("WARNING: No target words available - some features may be limited")
else:
    print(f"Dashboard ready: {len(decades)} decades, {len(target_words_list)} target words")


# Based on ideas and code from: NetworkX Developers, "NetworkX Documentation"
# URL: https://networkx.org/documentation/stable/
# Retrieved: September 2025
#
# Note:
# This file integrates ~1000+ lines of adapted code and original functions.
# Adaptations include parameter changes, new thresholds, and integration
# with semantic network dashboards. See LICENSE.txt (BSD) for original terms.


# CONFIGURATION
SIDEBAR_WIDTH = "200px"
CONTENT_MARGIN_LEFT = "250px"
DEFAULT_NEIGHBORS = 5
DEFAULT_THRESHOLD = 0.1
DEFAULT_DEGREE_CENTRALITY = 0

# STYLING
SIDEBAR_STYLE = {
    "width": SIDEBAR_WIDTH,
    "padding": "10px",
    "background-color": "whitesmoke",
    "height": "100vh",
    "position": "fixed",
    "left": "0",
    "top": "0",
    "overflow-y": "auto"
}

STATS_STYLE = {
    "background-color": "white",
    "padding": "10px",
    "border-radius": "15px",
    "font-size": "12px"
}

CONTENT_STYLE = {
    "margin-left": CONTENT_MARGIN_LEFT,
    "padding": "10px"
}

# Community color palette
COMMUNITY_COLORS = [
    "rgb(255,0,0)", "rgb(50,205,50)", "rgb(0,0,255)", "rgb(255,165,0)",
    "rgb(128,0,128)", "rgb(255,20,147)", "rgb(0,128,128)", "rgb(255,255,0)",
    "rgb(255,0,255)", "rgb(0,255,255)", "rgb(128,0,0)", "rgb(0,128,0)",
    "rgb(0,0,128)", "rgb(128,128,0)", "rgb(75,0,130)", "rgb(255,69,0)",
    "rgb(192,192,192)", "rgb(128,128,128)", "rgb(255,99,71)", "rgb(124,252,0)"
]

# UTILITY FUNCTIONS
def dd_options(seq):
    """Convert sequence to dropdown options format."""
    return [{"label": s, "value": s} for s in seq]


def blend_rgb(c1, c2, default="rgb(128,128,128)"):
    """Blend two RGB colors or return default if blending fails."""
    try:
        if c1 == c2:
            return c1
        if c1.startswith("rgb(") and c2.startswith("rgb("):
            rgb1 = [int(x) for x in c1[4:-1].split(",")]
            rgb2 = [int(x) for x in c2[4:-1].split(",")]
            avg_rgb = [(rgb1[i] + rgb2[i]) // 2 for i in range(3)]
            return f"rgb({avg_rgb[0]},{avg_rgb[1]},{avg_rgb[2]})"
    except Exception:
        pass
    return default


def get_slider_marks(values):
    return {i: str(i) for i in values}


def create_spacer(height="15px"):
    return html.Div(style={"height": height})


def create_error_figure(message):
    return go.Figure().add_annotation(text=message, x=0.5, y=0.5, showarrow=False)

# APP INITIALIZATION
app = dash.Dash(__name__)
app.config.suppress_callback_exceptions = True

# UI COMPONENTS
def create_dropdown(dropdown_id, options, value, width=180):
    return dcc.Dropdown(
        id=dropdown_id,
        options=options,
        value=value,
        style={"width": width}
    )

def create_slider(slider_id, min_val, max_val, step, value, marks, tooltip=True):
    return dcc.Slider(
        id=slider_id,
        min=min_val,
        max=max_val,
        step=step,
        value=value,
        marks=marks,
        tooltip={"placement": "bottom", "always_visible": tooltip} if tooltip else None
    )

def create_common_controls(period_id, target_mode=False):
    controls = [
        create_spacer(),
        html.Label("Select a period:"),
        create_dropdown(period_id, dd_options(decades) if decades else [], decades[0] if decades else None),
        html.Br()
    ]
    
    if target_mode:
        target_dropdown_id = f"{period_id.split('-')[0]}-target-words-dropdown"
        controls.extend([
            html.Label("Select Target Word:"),
            create_dropdown(
                target_dropdown_id,
                [{"label": w.capitalize(), "value": w} for w in target_words_list] if target_words_list else [],
                target_words_list[0] if target_words_list else None
            ),
            html.Br()
        ])

    return controls

def network_sidebar(period_id, matrix_id, threshold_id, word_slider_id, stats_id, target_mode=False):
    controls = create_common_controls(period_id, target_mode)
    
    if matrix_id:
        controls.extend([
            html.Label("Matrix Type:"),
            dcc.RadioItems(
                id=matrix_id,
                options=[
                    {"label": "Co-occurrence", "value": "cooc"},
                    {"label": "PPMI", "value": "ppmi"}
                ],
                value="ppmi" if target_mode else "cooc"
            ),
            html.Br()
        ])

    if target_mode:
        controls.extend([
            html.Label("Enter A Word:"),
            dcc.Input(
                id="word-input",
                type="text",
                placeholder="Type any word...",
                value="",
                style={"width": 160, "padding": "10px", "border": "1px solid lightgray"}
            ),
            html.Br()
        ])

    controls.extend([
        create_spacer(),
        html.Label("Connection Strength:"),
        create_slider(threshold_id, 0, 5, 0.1, DEFAULT_THRESHOLD, get_slider_marks(range(0, 6))),
        html.Br()
    ])

    if target_mode:
        controls.extend([
            html.Label("Number of Neighbors:"),
            create_slider("neighbors-slider", 5, 500, 5, DEFAULT_NEIGHBORS, 
                         get_slider_marks([5, 100, 200, 300, 400, 500])),
            html.Br()
        ])
    else:
        controls.extend([
            html.Label("Number of Nodes:"),
            create_slider(word_slider_id, 5, 500, 5, DEFAULT_NEIGHBORS,
                         get_slider_marks([5, 100, 200, 300, 400, 500])),
            html.Br()
        ])

    centrality_id = "target-degree-centrality-ptile" if target_mode else "general-degree-centrality-ptile"
    controls.extend([
        html.Label("Degree Centrality Threshold (percentile):"),
        create_slider(centrality_id, 0, 100, 1, DEFAULT_DEGREE_CENTRALITY,
                     {i: f"{i}%" for i in range(0, 101, 25)}),
        html.Div(style={"height": "20px"}),
        html.Label("Network Statistics:"),
        html.Div(id=stats_id, style=STATS_STYLE)
    ])

    return html.Div(controls, style=SIDEBAR_STYLE)

def community_sidebar():
    controls = create_common_controls("community-decade-dropdown", target_mode=True)

    controls.extend([
        create_spacer(),
        html.Label("Connection Strength:"),
        create_slider("community-threshold-slider", 0, 5, 0.1, DEFAULT_THRESHOLD,
                     get_slider_marks(range(0, 6))),
        html.Br(),
        html.Label("Number of Neighbors:"),
        create_slider("community-neighbors-slider", 5, 500, 5, 50,
                     get_slider_marks([5, 100, 200, 300, 400, 500])),
        html.Br(),
        html.Label("Degree Centrality Threshold (percentile):"),
        create_slider("community-degree-centrality-ptile", 0, 100, 1, DEFAULT_DEGREE_CENTRALITY,
                     {i: f"{i}%" for i in range(0, 101, 25)}),
        html.Div(style={"height": "20px"}),
        html.Label("Community Statistics:"),
        html.Div(id="community-stats", style=STATS_STYLE)
    ])

    return html.Div(controls, style=SIDEBAR_STYLE)

def resistance_sidebar():
    controls = create_common_controls("resistance-decade-dropdown", target_mode=True)

    controls.extend([
        create_spacer(),
        html.Label("Number of Neighbors:"),
        create_slider("resistance-neighbors-slider", 5, 500, 5, DEFAULT_NEIGHBORS,
                     get_slider_marks([5, 100, 200, 300, 400, 500])),
        html.Br(),
        html.Label("Distance Threshold:"),
        create_slider("resistance-threshold-slider", 0.005, 0.020, 0.001, 0.012,
                     {0.005: "0.005", 0.008: "0.008", 0.010: "0.010", 0.012: "0.012", 0.015: "0.015", 0.018: "0.018", 0.020: "0.020"}),
        html.Br(),
        html.Label("Degree Centrality Threshold (percentile):"),
        create_slider("resistance-degree-centrality-ptile", 0, 100, 1, DEFAULT_DEGREE_CENTRALITY,
                     {i: f"{i}%" for i in range(0, 101, 25)}),
        html.Div(style={"height": "20px"}),
        html.Label("Resistance Distance Statistics:"),
        html.Div(id="resistance-stats", style=STATS_STYLE)
    ])

    return html.Div(controls, style=SIDEBAR_STYLE)

def statistics_sidebar():
    controls = [
        create_spacer(),
        html.Label("Select a period:"),
        create_dropdown("decade-stats", dd_options(decades) if decades else [],
                       decades[0] if decades else None),
        html.Br(),
        html.Label("Select Target Word:"),
        create_dropdown("target-word-stats",
                       [{"label": w.capitalize(), "value": w} for w in target_words_list] if target_words_list else [],
                       target_words_list[0] if target_words_list else None),
        html.Br(),
        create_spacer(),
        html.Label("Number of Neighbors:"),
        create_slider("neighbors-stats", 5, 500, 5, DEFAULT_NEIGHBORS,
                     get_slider_marks([5, 100, 200, 300, 400, 500])),
        html.Br(),
        html.Label("Degree Centrality Threshold (percentile):"),
        create_slider("degree-centrality-stats", 0, 100, 5, DEFAULT_DEGREE_CENTRALITY,
                     {i: f"{i}%" for i in range(0, 101, 25)})
    ]

    return html.Div(controls, style=SIDEBAR_STYLE)

# LAYOUT
def create_tab_header():
    return html.Div([
        dcc.Tabs(
            id="tabs",
            value="general-network",
            children=[
                dcc.Tab(label="General Network", value="general-network",
                       style={'width': '20%', 'textAlign': 'center'},
                       selected_style={'width': '20%', 'textAlign': 'center'}),
                dcc.Tab(label="Word Network Explorer", value="target-network",
                       style={'width': '20%', 'textAlign': 'center'},
                       selected_style={'width': '20%', 'textAlign': 'center'}),
                dcc.Tab(label="Community Detection", value="community-network",
                       style={'width': '20%', 'textAlign': 'center'},
                       selected_style={'width': '20%', 'textAlign': 'center'}),
                dcc.Tab(label="Resistance Distance", value="resistance-network",
                       style={'width': '20%', 'textAlign': 'center'},
                       selected_style={'width': '20%', 'textAlign': 'center'}),
                dcc.Tab(label="Statistics Table", value="statistics-table",
                       style={'width': '20%', 'textAlign': 'center'},
                       selected_style={'width': '20%', 'textAlign': 'center'})
            ],
            style={'width': '90%', 'display': 'flex'}
        )
    ], style={'margin-left': '220px', 'padding': '0px'})

def create_content_div(content_id, sidebar_func, graph_id, additional_content=None):
    """Create a standardized content div with sidebar and graph."""
    content = [
        sidebar_func(),
        html.Div([dcc.Graph(id=graph_id)], style=CONTENT_STYLE)
    ]

    if additional_content:
        content[1].children.extend(additional_content)

    return html.Div(
        id=content_id,
        children=content,
        style={"display": "none" if content_id != "general-content" else "flex"}
    )

# Main app layout
app.layout = html.Div([
    create_tab_header(),

    create_content_div(
        "general-content",
        lambda: network_sidebar("decade-dropdown", "matrix-type", "threshold-slider",
                               "word-count-slider", "general-stats"),
        "cooc-network"
    ),

    create_content_div(
        "target-content",
        lambda: network_sidebar("target-decade-dropdown", "target-matrix-type",
                               "target-threshold-slider", "neighbors-slider",
                               "target-stats", target_mode=True),
        "target-network"
    ),

    create_content_div("community-content", community_sidebar, "community-network"),

    create_content_div("resistance-content", resistance_sidebar, "resistance-network"),

    html.Div(
        id="statistics-content",
        children=[
            statistics_sidebar(),
            html.Div([
                html.Div(id="statistics-table-container", style={"margin-top": "20px"}),
                html.Div(id="statistics-summary", style={
                    "margin-top": "20px", "padding": "10px", "border-radius": "5px"
                })
            ], style=CONTENT_STYLE)
        ],
        style={"display": "none"}
    )
])

# Tab Visibility
@app.callback(
    [
        Output("general-content", "style"),
        Output("target-content", "style"),
        Output("community-content", "style"),
        Output("resistance-content", "style"),
        Output("statistics-content", "style")
    ],
    Input("tabs", "value")
)
def render_content(tab):
    base_style, hidden_style = {"display": "flex"}, {"display": "none"}
    if tab == "general-network":
        return base_style, hidden_style, hidden_style, hidden_style, hidden_style
    if tab == "target-network":
        return hidden_style, base_style, hidden_style, hidden_style, hidden_style
    if tab == "community-network":
        return hidden_style, hidden_style, base_style, hidden_style, hidden_style
    if tab == "resistance-network":
        return hidden_style, hidden_style, hidden_style, base_style, hidden_style
    if tab == "statistics-table":
        return hidden_style, hidden_style, hidden_style, hidden_style, base_style
    return base_style, hidden_style, hidden_style, hidden_style, hidden_style

# PLOTTING FUNCTIONS
def get_edge_weights_range(G):
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    return (min(edge_weights), max(edge_weights)) if edge_weights else (1, 1)

def create_edge_traces(G, pos, node_color_map, line_width_base=0.5, line_width_scale=2):
    """Create edge traces for plotly graph."""
    min_w, max_w = get_edge_weights_range(G)
    edge_traces = []
    
    for u, v in G.edges():
        w = G[u][v]["weight"]
        alpha = (w - min_w) / (max_w - min_w) if max_w > min_w else 0.5
        edge_traces.append(
            go.Scatter(
                x=[pos[u][0], pos[v][0]],
                y=[pos[u][1], pos[v][1]],
                line=dict(
                    width=line_width_base + line_width_scale * alpha,
                    color=blend_rgb(node_color_map[u], node_color_map[v])
                ),
                mode="lines",
                hoverinfo="none",
                showlegend=False
            )
        )
    return edge_traces

def create_node_trace(G, pos, node_color_map, highlight_nodes=None, node_info=None):
    node_x, node_y, node_text, node_colors, node_sizes = [], [], [], [], []
    
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_colors.append(node_color_map[n])
        node_sizes.append(24 if (highlight_nodes and n in highlight_nodes) else 16)
        
        # Create hover text
        if node_info and n in node_info:
            if node_info[n] == n:
                node_text.append(f"{n}")
            else:
                node_text.append(f"{n}<br>{node_info[n]}")
        else:
            node_text.append(f"{n}")

    return go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="middle center",
        marker=dict(size=node_sizes, color=node_colors, line=dict(width=0.1, color="black"), opacity=0.8),
        textfont=dict(size=10, color="black", family="Arial"),
        hoverinfo="text",
        hovertext=node_text,
        showlegend=False
    )

def create_base_figure(edge_traces, node_trace, title, height=700, width=800):
    fig = go.Figure(edge_traces + [node_trace])
    fig.update_layout(
        title=title,
        showlegend=False,
        hovermode="closest",
        margin=dict(b=20, l=5, r=5, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=height,
        width=width
    )
    return fig

def get_node_colors_by_strength(G, node_info, highlight_nodes=None):
    node_color_map = {}
    min_strength, max_strength = 0, 1
    
    if node_info and node_info.values():
        min_strength, max_strength = min(node_info.values()), max(node_info.values())

    for n in G.nodes():
        is_highlight = bool(highlight_nodes and n in highlight_nodes)
        if is_highlight:
            node_color_map[n] = "rgb(255,0,0)"
        elif node_info:
            t = (node_info[n] - min_strength) / (max_strength - min_strength + 1e-8)
            if t < 0.33:
                node_color_map[n] = f"rgb(255,{int(255*t/0.33)},0)"
            elif t < 0.67:
                node_color_map[n] = f"rgb({int(255*(1-(t-0.33)/0.34))},255,{int(255*((t-0.33)/0.34))})"
            else:
                node_color_map[n] = f"rgb(0,{int(255*(1-(t-0.67)/0.33))},255)"
        else:
            node_color_map[n] = "rgb(70,130,180)"
    
    return node_color_map

def plot_network(G, pos, node_info=None, highlight_nodes=None, matrix_name="Co-occurrence"):
    if node_info and isinstance(next(iter(node_info.values())), str):
        numeric_values = {}
        for node, info_str in node_info.items():
            try:
                if ":" in info_str:
                    numeric_values[node] = float(info_str.split(": ")[1])
                else:
                    numeric_values[node] = 0.0
            except (ValueError, IndexError):
                numeric_values[node] = 0.0
        node_color_map = get_node_colors_by_strength(G, numeric_values, highlight_nodes)
    else:
        node_color_map = get_node_colors_by_strength(G, node_info, highlight_nodes)
    
    edge_traces = create_edge_traces(G, pos, node_color_map)
    node_trace = create_node_trace(G, pos, node_color_map, highlight_nodes, node_info)
    return create_base_figure(edge_traces, node_trace, f"{matrix_name} Network")

def get_community_color_map(communities):
    unique_communities = list(set(communities.values()) - {None})
    color_map = {comm: COMMUNITY_COLORS[i % len(COMMUNITY_COLORS)] 
                for i, comm in enumerate(unique_communities)}
    color_map[None] = "rgb(128,128,128)"
    return color_map

def plot_community_network(G, pos, communities, matrix_name="Community Network"):
    color_map = get_community_color_map(communities)
    node_color_map = {n: color_map.get(communities.get(n, None)) for n in G.nodes()}
    
    edge_traces = create_edge_traces(G, pos, node_color_map, line_width_base=0.3, line_width_scale=1.5)
    
    visible_communities = set(communities.get(n, None) for n in G.nodes() if communities.get(n) is not None)
    comm_id_to_simple = {comm_id: i+1 for i, comm_id in enumerate(sorted(visible_communities))}
    
    node_info = {}
    for n in G.nodes():
        original_comm_id = communities.get(n, None)
        if original_comm_id is not None:
            simple_comm_num = comm_id_to_simple[original_comm_id]
            node_info[n] = f"Community: {simple_comm_num}"
        else:
            node_info[n] = f"Community: Unassigned"
    
    node_trace = create_node_trace(G, pos, node_color_map, node_info=node_info)
    
    unique_communities = len(set(communities.values()) - {None})
    title = f"{matrix_name} - Communities Detected: {unique_communities}"
    
    return create_base_figure(edge_traces, node_trace, title)

def plot_resistance_network(G, pos, target_word, resistance_data, matrix_name="Resistance Distance Network"):
    node_color_map = {}
    
    semantic_strengths = {}
    for node in G.nodes():
        strength = sum([G[node][neighbor]["weight"] for neighbor in G.neighbors(node)])
        semantic_strengths[node] = strength
    
    if semantic_strengths:
        min_strength = min(semantic_strengths.values())
        max_strength = max(semantic_strengths.values())
        
        for node in G.nodes():
            if node == target_word:
                node_color_map[node] = "rgb(255,0,0)"
            else:
                if max_strength > min_strength:
                    t = (semantic_strengths[node] - min_strength) / (max_strength - min_strength)
                else:
                    t = 0.5
                
                if t < 0.5:
                    node_color_map[node] = f"rgb({int(255*t*2)},255,0)"
                else:
                    node_color_map[node] = f"rgb(255,{int(255*(2-t*2))},{int(255*(t*2-1))})"
    else:
        for node in G.nodes():
            node_color_map[node] = "rgb(255,0,0)" if node == target_word else "rgb(70,130,180)"
    
    edge_traces = create_edge_traces(G, pos, node_color_map, line_width_base=0.5, line_width_scale=2)
    
    node_info = {}
    target_distances = resistance_data.get(target_word, {})
    for n in G.nodes():
        if n == target_word:
            node_info[n] = f"Target Word: {n}"
        else:
            distance = target_distances.get(n, 0)
            node_info[n] = f"Resistance Distance: {distance:.3f}"
    
    highlight_nodes = [target_word]
    node_trace = create_node_trace(G, pos, node_color_map, highlight_nodes, node_info)
    
    title = f"{matrix_name} - Target: {target_word}"
    return create_base_figure(edge_traces, node_trace, title)

# DATA PROCESSING FUNCTIONS
def get_target_word_table(decade, matrix_type, target_word, max_neighbors, degree_centrality_ptile=0):
    try:
        matrix = load_csr_matrix(matrix_type, decade)
        _, idxtoword = load_vocab()
        words = list(idxtoword.values())
        df = pd.DataFrame(matrix.toarray(), index=words, columns=words)
        
        if target_word not in df.index:
            return pd.DataFrame()
            
        return get_target_word_table_from_df(df, target_word, max_neighbors, degree_centrality_ptile)
    except Exception:
        return pd.DataFrame()

def get_target_word_table_from_df(df, target_word, max_neighbors, degree_centrality_ptile=0):
    if df is None or target_word not in df.index:
        return pd.DataFrame()
    
    row = df.loc[target_word].copy()
    row[target_word] = 0
    top_neighbors = row.sort_values(ascending=False).head(max_neighbors)
    
    G = nx.Graph()
    words_to_check = [target_word] + list(top_neighbors.index)
    
    for i, w1 in enumerate(words_to_check):
        for w2 in words_to_check[i + 1:]:
            if w1 in df.index and w2 in df.index:
                weight = df.loc[w1, w2]
                if weight > 0:
                    G.add_edge(w1, w2, weight=float(weight))
    
    if degree_centrality_ptile > 0 and G.number_of_nodes() > 1:
        G = filter_by_degree_centrality(G, degree_centrality_ptile)
        if target_word not in G.nodes() and top_neighbors.size > 0:
            top_neighbor = top_neighbors.index[0]
            G.add_edge(target_word, top_neighbor, weight=float(top_neighbors.iloc[0]))
        filtered_neighbors = [n for n in top_neighbors.index if n in G.nodes()]
        top_neighbors = top_neighbors[filtered_neighbors]
    
    degree_centrality_dict = dict(nx.degree_centrality(G)) if G.number_of_nodes() > 0 else {}
    
    table_data = []
    target_strength = df.loc[target_word].sum() - df.loc[target_word, target_word]
    target_centrality = degree_centrality_dict.get(target_word, 0.0)
    
    table_data.append({
        "Word": target_word,
        "Word Type": "Target",
        "PPMI Score with Target": "-",
        "Total Semantic Strength": f"{target_strength:.3f}",
        "Network Centrality": f"{target_centrality:.3f}" if degree_centrality_dict else "-",
        "Similarity Rank": 0
    })
    
    for rank, (neighbor, weight) in enumerate(top_neighbors.items(), 1):
        neighbor_strength = df.loc[neighbor].sum() - df.loc[neighbor, neighbor]
        neighbor_centrality = degree_centrality_dict.get(neighbor, 0.0)
        table_data.append({
            "Word": neighbor,
            "Word Type": "Neighbor",
            "PPMI Score with Target": f"{float(weight):.3f}",
            "Total Semantic Strength": f"{neighbor_strength:.3f}",
            "Network Centrality": f"{neighbor_centrality:.3f}" if degree_centrality_dict else "-",
            "Similarity Rank": rank
        })

    return pd.DataFrame(table_data)

@app.callback(
    [Output("cooc-network", "figure"), Output("general-stats", "children")],
    [
        Input("decade-dropdown", "value"),
        Input("matrix-type", "value"),
        Input("threshold-slider", "value"),
        Input("word-count-slider", "value"),
        Input("general-degree-centrality-ptile", "value")
    ],
)
def update_cooc_network(decade, matrix_type, threshold_value, word_count, degree_centrality_ptile):
    if not decade:
        return go.Figure().add_annotation(text="Select a period to view the network", x=0.5, y=0.5, showarrow=False), "No data selected"

    try:
        matrix = load_csr_matrix(matrix_type, decade)
        _, idxtoword = load_vocab()
        words = list(idxtoword.values())
        df = pd.DataFrame(matrix.toarray(), index=words, columns=words)
    except FileNotFoundError as e:
        error_msg = f"Data file not found for {decade}. Please ensure all data has been generated."
        return create_error_figure(error_msg), f"Missing data: {matrix_type}_{decade}"
    except Exception as e:
        error_msg = f"Error loading {matrix_type} data for {decade}: {str(e)}"
        return create_error_figure(error_msg), f"Data error: {str(e)}"

    if df.shape[0] > word_count:
        df = df.iloc[:word_count, :word_count]

    threshold = compute_threshold(df, matrix_type, threshold_value)
    G = build_knn_graph(df.values, list(df.index), threshold, k=2)

    if G.number_of_nodes() > 0 and degree_centrality_ptile > 0:
        G = filter_by_degree_centrality(G, degree_centrality_ptile)

    if G.number_of_nodes() == 0:
        return create_error_figure("No connections found with current threshold. Try lowering the connection strength."), "No connections"

    pos = spring_pos(G, k=2, iters=100, seed=42)

    matrix_display_name = "Co-occurrence" if matrix_type == "cooc" else "PPMI"
    
    edge_labels = {}
    numeric_values = {}
    for node in G.nodes():
        if node in df.index:
            connections = []
            total_weight = 0
            for neighbor in G.neighbors(node):
                if neighbor in df.index:
                    edge_weight = df.loc[node, neighbor]
                    connections.append(edge_weight)
                    total_weight += edge_weight
            
            numeric_values[node] = total_weight / max(1, len(connections)) if connections else 0
            
            edge_labels[node] = node

    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    density = nx.density(G)

    degree_centrality = dict(nx.degree_centrality(G))
    avg_centrality = np.mean(list(degree_centrality.values())) if degree_centrality else 0

    stats_text = [
        html.Div(f"Nodes: {num_nodes}", style={"margin-bottom": "3px"}),
        html.Div(f"Edges: {num_edges}", style={"margin-bottom": "3px"}),
        html.Div(f"Density: {density:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Threshold: {threshold:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Degree Centrality Percentile: {degree_centrality_ptile}%", style={"margin-bottom": "3px"}),
        html.Div(f"Avg Degree Centrality: {avg_centrality:.3f}", style={"margin-bottom": "3px"})
    ]

    node_color_map = get_node_colors_by_strength(G, numeric_values, None)
    edge_traces = create_edge_traces(G, pos, node_color_map)
    node_trace = create_node_trace(G, pos, node_color_map, None, edge_labels)
    fig = create_base_figure(edge_traces, node_trace, f"{matrix_display_name} Network")
    return fig, stats_text

@app.callback(
    [Output("target-network", "figure"), Output("target-stats", "children")],
    [
        Input("target-decade-dropdown", "value"),
        Input("target-matrix-type", "value"),
        Input("target-target-words-dropdown", "value"),
        Input("word-input", "value"),
        Input("target-threshold-slider", "value"),
        Input("neighbors-slider", "value"),
        Input("target-degree-centrality-ptile", "value")
    ],
)
def update_target_network(
    decade, matrix_type, selected_word, custom_word, threshold_value, max_neighbors, degree_centrality_ptile
):
    if not decade:
        return create_error_figure("Select a period"), "No period selected"

    target = (custom_word.strip().lower() if custom_word and custom_word.strip() else selected_word)
    if not target:
        return create_error_figure("Select or enter a target word"), "No target word"

    try:
        matrix = load_csr_matrix(matrix_type, decade)
        _, idxtoword = load_vocab()
        words = list(idxtoword.values())
        df = pd.DataFrame(matrix.toarray(), index=words, columns=words)
    except FileNotFoundError as e:
        error_msg = f"Data file not found for {decade}. Please ensure all data has been generated."
        return go.Figure().add_annotation(text=error_msg, x=0.5, y=0.5, showarrow=False), f"Missing data: {matrix_type}_{decade}"
    except Exception as e:
        error_msg = f"Error loading {matrix_type} data for {decade}: {str(e)}"
        return go.Figure().add_annotation(text=error_msg, x=0.5, y=0.5, showarrow=False), f"Data error: {str(e)}"

    threshold = compute_threshold(df, matrix_type, threshold_value)

    if target not in df.index:
        return (
            go.Figure().add_annotation(text=f"Target word '{target}' not found in {decade} data. Try a different word or period.", x=0.5, y=0.5, showarrow=False),
            f"'{target}' not found in {decade}"
        )

    G = nx.Graph()
    G.add_node(target)

    row = df.loc[target].copy()
    row[target] = 0
    neighbors = row[row > threshold].sort_values(ascending=False).head(max_neighbors)

    for nb, w in neighbors.items():
        G.add_node(nb)
        G.add_edge(target, nb, weight=float(w))

    nb_list = list(neighbors.index)
    for i, w1 in enumerate(nb_list):
        for w2 in nb_list[i + 1:]:
            if df.loc[w1, w2] > threshold:
                G.add_edge(w1, w2, weight=float(df.loc[w1, w2]))

    if G.number_of_nodes() > 1 and degree_centrality_ptile > 0:
        degree_centrality = dict(nx.degree_centrality(G))
        values = list(degree_centrality.values())
        if values:
            threshold_val = np.percentile(values, degree_centrality_ptile)
            nodes_to_keep = [n for n, cent in degree_centrality.items() if cent >= threshold_val or n == target]
            G = G.subgraph(nodes_to_keep).copy()

    if G.number_of_nodes() == 0:
        return go.Figure().add_annotation(text="No connections found. Try lowering the connection strength.", x=0.5, y=0.5, showarrow=False), "No connections found"

    degree_centrality = dict(nx.degree_centrality(G))
    avg_centrality = np.mean(list(degree_centrality.values())) if degree_centrality else 0

    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    target_degree = G.degree(target) if target in G else 0

    stats_text = [
        html.Div(f"Neighbors: {len([n for n in G.nodes() if n != target])}", style={"margin-bottom": "3px"}),
        html.Div(f"Nodes: {num_nodes}", style={"margin-bottom": "3px"}),
        html.Div(f"Edges: {num_edges}", style={"margin-bottom": "3px"}),
        html.Div(f"Target Degree: {target_degree}", style={"margin-bottom": "3px"}),
        html.Div(f"Threshold: {threshold:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Degree Centrality Percentile: {degree_centrality_ptile}%", style={"margin-bottom": "3px"}),
        html.Div(f"Avg Degree Centrality: {avg_centrality:.3f}", style={"margin-bottom": "3px"})
    ]

    pos = spring_pos(G, k=3, iters=150, seed=42)

    matrix_display_name = "Co-occurrence" if matrix_type == "cooc" else "PPMI"

    edge_labels = {}
    numeric_values = {}
    for node in G.nodes():
        if node in df.index:
            if node == target:
                connections = []
                total_weight = 0
                for neighbor in G.neighbors(node):
                    if neighbor in df.index:
                        edge_weight = df.loc[node, neighbor]
                        total_weight += edge_weight
                
                numeric_values[node] = total_weight / max(1, G.degree(node)) if G.degree(node) > 0 else 0
                
                edge_labels[node] = node
            else:
                if target in df.index:
                    target_connection = df.loc[node, target]
                    numeric_values[node] = target_connection
                    edge_labels[node] = f"{matrix_display_name}: {target_connection:.3f}"
                else:
                    numeric_values[node] = 0
                    edge_labels[node] = f"{matrix_display_name}: 0.000"

    node_color_map = get_node_colors_by_strength(G, numeric_values, [target])
    edge_traces = create_edge_traces(G, pos, node_color_map)
    node_trace = create_node_trace(G, pos, node_color_map, [target], edge_labels)
    fig = create_base_figure(edge_traces, node_trace, f"{matrix_display_name} Target Network")    

    return fig, stats_text

@app.callback(
    [Output("community-network", "figure"), Output("community-stats", "children")],
    [
        Input("community-decade-dropdown", "value"),
        Input("community-target-words-dropdown", "value"),
        Input("community-threshold-slider", "value"),
        Input("community-neighbors-slider", "value"),
        Input("community-degree-centrality-ptile", "value"),
    ],
)
def update_community_network(decade, selected_word, threshold_value, max_neighbors, degree_centrality_ptile):
    matrix_type = "ppmi"
    if not decade:
        return go.Figure().add_annotation(text="Select a period", x=0.5, y=0.5, showarrow=False), "No period selected"

    target = selected_word
    if not target:
        try:
            _, idxtoword = load_vocab()
            target = list(idxtoword.values())[0] if idxtoword else None
        except:
            target = None
    
    if not target:
        return go.Figure().add_annotation(text="Select a target word", x=0.5, y=0.5, showarrow=False), "No target word"

    communities = get_community_labels(decade)
    if not communities:
        return go.Figure().add_annotation(text="No community data available for this decade", x=0.5, y=0.5, showarrow=False), "No community data available"

    try:
        matrix = load_csr_matrix(matrix_type, decade)
        _, idxtoword = load_vocab()
        words = list(idxtoword.values())
        df = pd.DataFrame(matrix.toarray(), index=words, columns=words)
    except Exception as e:
        return go.Figure().add_annotation(text=f"Data loading error: {str(e)}", x=0.5, y=0.5, showarrow=False), f"Data error"

    if target not in df.index:
        return go.Figure().add_annotation(text=f"Target word '{target}' not in data", x=0.5, y=0.5, showarrow=False), f"'{target}' not found"

    threshold = compute_threshold(df, matrix_type, threshold_value)
    G = nx.Graph()
    G.add_node(target)

    row = df.loc[target].copy()
    row[target] = 0
    neighbors = row[row > threshold].sort_values(ascending=False).head(max_neighbors)

    community_neighbors = {}
    for nb, w in neighbors.items():
        if nb in communities:
            comm = communities[nb]
            if comm not in community_neighbors:
                community_neighbors[comm] = []
            community_neighbors[comm].append((nb, w))

    selected_neighbors = []
    for comm in community_neighbors:
        comm_neighbors = sorted(community_neighbors[comm], key=lambda x: x[1], reverse=True)
        selected_neighbors.extend(comm_neighbors[:2])

    if len(selected_neighbors) < max_neighbors:
        remaining = [(nb, w) for nb, w in neighbors.items() if nb not in [n for n, _ in selected_neighbors]]
        selected_neighbors.extend(remaining[:max_neighbors - len(selected_neighbors)])

    for nb, w in selected_neighbors[:max_neighbors]:
        G.add_node(nb)
        G.add_edge(target, nb, weight=float(w))

    nb_list = list(G.nodes())
    for i, w1 in enumerate(nb_list):
        for w2 in nb_list[i + 1:]:
            if w1 in df.index and w2 in df.index:
                weight = df.loc[w1, w2]
                if weight > threshold:
                    G.add_edge(w1, w2, weight=float(weight))

    if G.number_of_nodes() > 1 and degree_centrality_ptile > 0:
        degree_centrality = dict(nx.degree_centrality(G))
        values = list(degree_centrality.values())
        if values:
            threshold_val = np.percentile(values, degree_centrality_ptile)
            nodes_to_keep = [n for n, cent in degree_centrality.items() if cent >= threshold_val or n == target]
            G = G.subgraph(nodes_to_keep).copy()

    if G.number_of_nodes() == 0:
        return go.Figure().add_annotation(text="No connections", x=0.5, y=0.5, showarrow=False), "No connections found"

    filtered_comm = {n: communities.get(n, None) for n in G.nodes()}
    pos = spring_pos(G, k=3, iters=150, seed=42)

    degree_centrality = dict(nx.degree_centrality(G))
    avg_centrality = np.mean(list(degree_centrality.values())) if degree_centrality else 0

    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    target_degree = G.degree(target) if target in G else 0
    target_community = communities.get(target, None)

    counts = {}
    for n, c in filtered_comm.items():
        if c is not None:
            counts[c] = counts.get(c, 0) + 1

    num_comm = len(counts)
    
    visible_communities = set(communities.get(n, None) for n in G.nodes() if communities.get(n) is not None)
    comm_id_to_simple = {comm_id: i+1 for i, comm_id in enumerate(sorted(visible_communities))}
    
    target_community_simple = None
    if target_community is not None and target_community in comm_id_to_simple:
        target_community_simple = comm_id_to_simple[target_community]

    stats_text = [
        html.Div(f"Neighbors: {len([n for n in G.nodes() if n != target])}", style={"margin-bottom": "3px"}),
        html.Div(f"Nodes: {num_nodes}", style={"margin-bottom": "3px"}),
        html.Div(f"Edges: {num_edges}", style={"margin-bottom": "3px"}),
        html.Div(f"Target Degree: {target_degree}", style={"margin-bottom": "3px"}),
        html.Div(f"Target Community: {target_community_simple if target_community_simple is not None else 'None'}", style={"margin-bottom": "3px"}),
        html.Div(f"Communities: {num_comm}", style={"margin-bottom": "3px"}),
        html.Div(f"Threshold: {threshold:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Degree Centrality Percentile: {degree_centrality_ptile}%", style={"margin-bottom": "3px"}),
        html.Div(f"Avg Degree Centrality: {avg_centrality:.3f}", style={"margin-bottom": "3px"})
    ]

    fig = plot_community_network(G, pos, filtered_comm, f"PPMI Community Network - Target: {target}")
    return fig, stats_text

@app.callback(
    [Output("resistance-network", "figure"), Output("resistance-stats", "children")],
    [
        Input("resistance-decade-dropdown", "value"),
        Input("resistance-target-words-dropdown", "value"),
        Input("resistance-neighbors-slider", "value"),
        Input("resistance-threshold-slider", "value"),
        Input("resistance-degree-centrality-ptile", "value")
    ]
)
def update_resistance_network(decade, selected_word, max_neighbors, distance_threshold, degree_centrality_ptile):
    if not decade:
        return go.Figure().add_annotation(text="Select a period", x=0.5, y=0.5, showarrow=False), "No period selected"

    target = selected_word
    if not target:
        try:
            _, idxtoword = load_vocab()
            target = list(idxtoword.values())[0] if idxtoword else None
        except:
            target = None
    
    if not target:
        return go.Figure().add_annotation(text="Select a target word", x=0.5, y=0.5, showarrow=False), "No target word"

    try:
        matrix = load_csr_matrix("ppmi", decade)
        _, idxtoword = load_vocab()
        words = list(idxtoword.values())
        df = pd.DataFrame(matrix.toarray(), index=words, columns=words)
        resistance_data = get_resistance_distance(decade)
        
        if not resistance_data or target not in resistance_data:
            return go.Figure().add_annotation(text=f"No resistance data for '{target}'", x=0.5, y=0.5, showarrow=False), f"No resistance data for '{target}'"
        
        target_distances = resistance_data[target]
        valid_nodes = [(node, dist) for node, dist in target_distances.items() 
                      if node in df.index and dist <= distance_threshold]
        valid_nodes.sort(key=lambda x: x[1])
        valid_nodes = valid_nodes[:max_neighbors + 1]
        selected_nodes = [n for n, _ in valid_nodes]
        
        if target not in selected_nodes:
            selected_nodes.append(target)
        
        G = nx.Graph()
        G.add_nodes_from(selected_nodes)
        
        ppmi_threshold = 0.01
        df_sub = df.loc[selected_nodes, selected_nodes]
        
        for i, n1 in enumerate(selected_nodes):
            for j, n2 in enumerate(selected_nodes):
                if i < j:
                    weight = float(df_sub.loc[n1, n2])
                    if weight > ppmi_threshold:
                        G.add_edge(n1, n2, weight=weight)
        
        if G.number_of_edges() == 0 and len(selected_nodes) > 1:
            for i in range(min(3, len(selected_nodes)-1)):
                if selected_nodes[i] != target:
                    G.add_edge(target, selected_nodes[i], weight=0.05)
                    
        network_title = "Resistance Distance + PPMI Network"
            
        if G.number_of_nodes() == 0:
            return go.Figure().add_annotation(text="No connections found", x=0.5, y=0.5, showarrow=False), "No connections found"
            
        if G.number_of_nodes() > 1 and degree_centrality_ptile > 0:
            degree_centrality = dict(nx.degree_centrality(G))
            values = list(degree_centrality.values())
            if values:
                threshold_val = np.percentile(values, degree_centrality_ptile)
                nodes_to_keep = [n for n, cent in degree_centrality.items() if cent >= threshold_val or n == target]
                G = G.subgraph(nodes_to_keep).copy()

        if G.number_of_nodes() == 0:
            return go.Figure().add_annotation(text="No network to display", x=0.5, y=0.5, showarrow=False), "No network"
    except Exception as e:
        error_msg = f"Error processing resistance data: {str(e)}"
        return go.Figure().add_annotation(text=error_msg, x=0.5, y=0.5, showarrow=False), f"Error: {str(e)}"

    pos = spring_pos(G, k=3, iters=150, seed=42)

    degree_centrality = dict(nx.degree_centrality(G))
    avg_centrality = np.mean(list(degree_centrality.values())) if degree_centrality else 0

    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    
    target_distances = resistance_data.get(target, {})
    distances = [target_distances.get(n, 0) for n in G.nodes() if n != target and n in target_distances]
    avg_res = np.mean(distances) if distances else 0

    stats_text = [
        html.Div(f"Nodes: {num_nodes}", style={"margin-bottom": "3px"}),
        html.Div(f"Edges: {num_edges}", style={"margin-bottom": "3px"}),
        html.Div(f"Network Type: Resistance + PPMI", style={"margin-bottom": "3px"}),
        html.Div(f"Distance Threshold: {distance_threshold:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Selected Neighbors: {len([n for n in G.nodes() if n != target])}", style={"margin-bottom": "3px"}),
        html.Div(f"Avg Resistance: {avg_res:.3f}", style={"margin-bottom": "3px"}),
        html.Div(f"Degree Centrality Percentile: {degree_centrality_ptile}%", style={"margin-bottom": "3px"}),
        html.Div(f"Avg Degree Centrality: {avg_centrality:.3f}", style={"margin-bottom": "3px"})
    ]

    fig = plot_resistance_network(G, pos, target, resistance_data, network_title)
    return fig, stats_text

@app.callback(
    [Output("statistics-table-container", "children"), Output("statistics-summary", "children")],
    [
        Input("target-word-stats", "value"),
        Input("neighbors-stats", "value"),
        Input("decade-stats", "value"),
        Input("degree-centrality-stats", "value")
    ],
)
def update_statistics_table(target_word_selected, max_neighbors, decade, degree_centrality_ptile):
    matrix_type = "ppmi"
    word_to_analyze = target_word_selected
    
    if not word_to_analyze and target_words_list:
        word_to_analyze = target_words_list[0]
        
    if not word_to_analyze or not decade:
        return html.Div("Select a target word to view statistics.", 
                       style={"padding": "20px", "textAlign": "center", "fontSize": "16px"}), ""

    try:
        stats_df = get_target_word_table(decade, matrix_type, word_to_analyze, max_neighbors, degree_centrality_ptile)

        if stats_df is None or stats_df.empty:
            return html.Div(f"Word '{word_to_analyze}' not found in {decade} data.",
                           style={"padding": "20px", "textAlign": "center", "fontSize": "16px", "color": "red"}), ""

        table = html.Div([
            dash_table.DataTable(
                id="statistics-datatable",
                data=stats_df.to_dict("records"),
                columns=[{"name": i, "id": i} for i in stats_df.columns],
                style_table={"overflowX": "auto"},
                style_cell={
                    "textAlign": "left",
                    "padding": "10px",
                    "fontFamily": "Arial",
                    "fontSize": "14px",
                    "whiteSpace": "normal",
                    "height": "auto"
                },
                style_header={"fontWeight": "bold", "textAlign": "center"},
                style_data_conditional=[
                    {"if": {"row_index": 0}, "backgroundColor": "rgb(255, 248, 220)", "fontWeight": "bold"},
                    {"if": {"row_index": "odd"}, "backgroundColor": "rgb(248, 248, 248)"},
                ],
                page_size=25
            )
        ], style={"width": "100%", "padding": "10px"})

        return table, ""
    except Exception as e:
        return html.Div(f"Error: {str(e)}",
                       style={"padding": "20px", "textAlign": "center", "fontSize": "16px", "color": "red"}), ""


if __name__ == "__main__":
    import multiprocessing
    if hasattr(multiprocessing, 'set_start_method'):
        try:
            multiprocessing.set_start_method('spawn', force=True)
        except RuntimeError:
            pass

    if not decades and not target_words_list:
        print("CRITICAL: No data is available!")
        print("Please ensure you have:")
        print("1. XML files in the correct directory")
        print("2. Run the main pipeline first")
        print("\nAttempting to generate data now...")

        try:
            from pipeline_generator import main as run_pipeline
            run_pipeline()

            decades, target_words_list = ensure_all_data_ready()

            if not decades:
                print("Data generation failed. Please check your setup.")
                exit(1)

        except Exception as e:
            print(f"Error generating data: {e}")
            print("Please check your XML files and dependencies.")
            exit(1)
    
    print("Dashboard Starting")

    try:
        app.run(debug=True)
    except KeyboardInterrupt:
        print("\n\nDashboard stopped by user.")
    except Exception as e:
        print(f"\n\nDashboard error: {e}")
        print("Please check your setup and try again.")