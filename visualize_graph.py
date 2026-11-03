"""Step 08: create the PyVis overview graph from the notebook."""
import sys
sys.dont_write_bytecode = True



def make_network(graph, nodes, edge_rows, path, height="720px", seed=None):
    import networkx as nx
    from pyvis.network import Network
    from pipeline_common import CONFIG, core
    network = Network(height=height, width="100%", directed=True, cdn_resources="in_line")
    network.toggle_physics(False)
    nodes = set(nodes)
    layout = nx.spring_layout(graph.subgraph(nodes).to_undirected(),
                              seed=int(CONFIG["random_seed"] if seed is None else seed), iterations=30, scale=900)
    for node in nodes:
        data = graph.nodes[node]
        network.add_node(node, label=node, group=str(data.get("community_id", "")),
                         title=f"type={data.get('type')} | community={data.get('community_id')}",
                         x=float(layout[node][0]), y=float(layout[node][1]))
    for subject, obj, data in edge_rows:
        network.add_edge(subject, obj, label=data.get("relation", ""),
                         title=f"{data.get('evidence', '')}\n{core.page_label(data.get('pages', []))}")
    html = network.generate_html(notebook=False)
    path.write_text(html, encoding="utf-8")
    return path


def render_overview(graph, output, seed, config):
    from pipeline_common import ram_guard
    max_nodes, max_edges = 800, 2500
    if graph.number_of_nodes() <= max_nodes:
        overview_nodes = set(graph.nodes())
    else:
        overview_nodes = {node for node, _ in
                          sorted(graph.degree, key=lambda item: -item[1])[:max_nodes]}
    overview_edges = []
    for subject, obj, data in graph.edges(data=True):
        if subject in overview_nodes and obj in overview_nodes:
            overview_edges.append((subject, obj, data))
            if len(overview_edges) >= max_edges:
                break
    ram_guard(config)
    make_network(graph, overview_nodes, overview_edges, output, seed=seed)
    print(f"Đồ thị tổng quát: {output} | hiển thị: {len(overview_nodes)} nodes, "
          f"{len(overview_edges)} edges")


def main(argv=None):
    from revision_pipeline import stage_argument, overview_stage, revision_file
    import json
    root = stage_argument("overview", argv)
    from revision_safety import prepare_environment
    prepare_environment(root)
    config = json.loads(revision_file(root, "inputs/config.json").read_bytes())
    overview_stage(root, lambda graph, output: render_overview(graph, output, int(config["random_seed"]), config))


if __name__ == "__main__":
    main()
