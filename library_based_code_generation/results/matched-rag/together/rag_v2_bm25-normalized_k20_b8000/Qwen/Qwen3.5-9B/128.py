from nodegraphqt import NodeGraphQt

def create_node_graph():
    """Creates a new NodeGraphQt instance."""
    return NodeGraphQt()

def zoom_in(graph):
    """Zooms in on the node graph."""
    current_zoom = graph.get_zoom()
    graph.set_zoom(current_zoom * 1.2)

def zoom_out(graph):
    """Zooms out on the node graph."""
    current_zoom = graph.get_zoom()
    graph.set_zoom(current_zoom / 1.2)

def reset_zoom(graph):
    """Resets the zoom level to default."""
    graph.reset_zoom()

def set_layout_direction(graph, direction):
    """Sets the layout direction to horizontal or vertical."""
    graph.set_layout_direction(direction)

def open_session(graph, path):
    """Opens a session from a file path."""
    graph.open(path)

def import_nodes(graph, path):
    """Imports nodes from a file path."""
    graph.import_nodes(path)

def save_session(graph, path):
    """Saves the current session to a file path."""
    graph.save(path)

def clear_session(graph):
    """Clears the current session."""
    graph.clear_session()

def clear_undo_history(graph):
    """Clears the undo history."""
    graph.clear_undo_stack()

def copy_nodes(graph):
    """Copies selected nodes."""
    graph.copy()

def cut_nodes(graph):
    """Cuts selected nodes."""
    graph.cut()

def paste_nodes(graph):
    """Pastes previously copied or cut nodes."""
    graph.paste()

def delete_selected(graph):
    """Deletes selected nodes."""
    graph.delete()

def extract_selected(graph):
    """Extracts selected nodes into a new graph."""
    graph.extract()

def clear_connections_of(graph, node_id):
    """Clears all connections of a specific node."""
    graph.clear_connections(node_id)

def select_all(graph):
    """Selects all nodes in the graph."""
    graph.select_all()

def clear_selection(graph):
    """Clears the current selection."""
    graph.clear_selection()

def invert_selection(graph):
    """Inverts the current selection."""
    graph.invert_selection()

def disable_selected(graph):
    """Disables selected nodes."""
    graph.disable()

def duplicate_selected(graph):
    """Duplicates selected nodes."""
    graph.duplicate()

def expand_group(graph, group_id):
    """Expands a node group."""
    graph.expand_group(group_id)

def fit_zoom_to_selected(graph):
    """Fits the zoom level to the selected nodes."""
    graph.fit_to_selection()

def show_undo_list(graph):
    """Shows the undo list."""
    graph.show_undo_list()

def set_pipe_style(graph, style):
    """Sets the pipe style to curved, straight, or angled."""
    graph.set_pipe_layout(style)

def set_background_grid(graph, style):
    """Sets the background grid style to none, dots, or lines."""
    graph.set_background_grid(style)

def auto_layout_downstream(graph):
    """Auto layouts nodes downstream."""
    graph.auto_layout_nodes('downstream')

def auto_layout_upstream(graph):
    """Auto layouts nodes upstream."""
    graph.auto_layout_nodes('upstream')

def toggle_node_search(graph):
    """Toggles the node search visibility."""
    graph.toggle_node_search()

def zoom_to_nodes(graph, node_ids):
    """Zooms to fit specific node IDs."""
    graph.zoom_to_nodes(node_ids)

def connect_nodes(graph, source_id, target_id):
    """Connects a source node to a target node."""
    graph.connect_to(source_id, target_id)

def get_node_data(graph, node_id):
    """Gets the data of a specific node."""
    return graph.to_dict(node_id)

def focus_on_node(graph, node_id):
    """Focuses the view on a specific node."""
    graph._on_focus_to_node(node_id)

def set_viewer_zoom(graph, zoom_level):
    """Sets the viewer zoom level directly."""
    graph._set_viewer_zoom(zoom_level)

def clear_bin(graph):
    """Clears the bin."""
    graph.clear_bin()

def clear_registered_nodes(graph):
    """Clears all registered nodes."""
    graph.clear_registered_nodes()

def clear_actions(graph):
    """Clears all actions."""
    graph._clear_actions()