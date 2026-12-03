import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, GraphicsLayoutWidget
from PyQt5.QtCore import Qt, QPointF
from pyqtgraph import GraphItem, GraphicsView, GraphicsScene, GraphicsItem, Pen, TextItem, Point, Vector
import math

class CustomGraphItem(GraphItem):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFlag(self.ItemIsMovable)
        self.setFlag(self.ItemIsSelectable)
        self.nodes = []
        self.connections = []
        self.node_items = []
        self.text_items = []
        self.setup_pen = Pen(color=(200, 200, 200), width=1)
        self.node_pen = Pen(color=(255, 0, 0), width=2)
        self.node_brush = (255, 255, 255, 200)
        
    def add_node(self, pos, label):
        node = Point(pos[0], pos[1])
        self.nodes.append(node)
        
        # Create node graphic
        node_item = GraphicsItem()
        node_item.setPos(pos)
        node_item.setFlag(node_item.ItemIsMovable)
        node_item.setFlag(node_item.ItemIsSelectable)
        node_item.setPen(self.node_pen)
        node_item.setBrush(self.node_brush)
        node_item.setShape('circle', radius=5)
        self.node_items.append(node_item)
        
        # Create label
        text = TextItem(label)
        text.setPos(pos[0], pos[1] + 10)
        self.text_items.append(text)
        
        self.update()
        
    def add_connection(self, start_pos, end_pos, style='solid'):
        self.connections.append((start_pos, end_pos, style))
        self.update()
        
    def set_data(self, nodes_data, connections_data):
        """
        nodes_data: list of (x, y, label)
        connections_data: list of ((x1, y1), (x2, y2), style)
        """
        self.nodes = []
        self.node_items = []
        self.text_items = []
        self.connections = []
        
        for pos, label in nodes_data:
            self.add_node(pos, label)
            
        for start, end, style in connections_data:
            self.add_connection(start, end, style)
            
        self.update()
        
    def mouseDragEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
            
        if ev.isStart():
            # Find which node is being dragged
            for i, node_item in enumerate(self.node_items):
                if node_item.contains(ev.pos()):
                    self.node_items[i].setFlag(self.node_items[i].ItemIsMovable, True)
                    break
                    
        ev.accept()
        
    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            print(f"Node clicked at: {ev.pos()}")
            ev.accept()
            
    def update(self):
        # Update connections
        for i, (start, end, style) in enumerate(self.connections):
            # Find corresponding node items
            start_item = None
            end_item = None
            
            for j, node in enumerate(self.nodes):
                if math.hypot(node[0] - start[0], node[1] - start[1]) < 5:
                    start_item = self.node_items[j]
                if math.hypot(node[0] - end[0], node[1] - end[1]) < 5:
                    end_item = self.node_items[j]
                    
            if start_item and end_item:
                # Draw connection line
                pen = Pen(color=(100, 100, 100), width=1)
                if style == 'dashed':
                    pen.setStyle('dash')
                elif style == 'dotted':
                    pen.setStyle('dot')
                    
                # Create a temporary graphics item for the line
                line_item = GraphicsItem()
                line_item.setPen(pen)
                line_item.setPos(start[0], start[1])
                line_item.setShape('line', start=(start[0], start[1]), end=(end[0], end[1]))
                
        # Update node positions
        for i, node in enumerate(self.nodes):
            if i < len(self.node_items):
                self.node_items[i].setPos(node[0], node[1])
                if i < len(self.text_items):
                    self.text_items[i].setPos(node[0], node[1] + 10)
                    
        super().update()

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('pyqtgraph example: CustomGraphItem')
        self.setGeometry(100, 100, 800, 600)
        
        layout = QVBoxLayout()
        self.graph_widget = GraphicsLayoutWidget()
        layout.addWidget(self.graph_widget)
        self.setLayout(layout)
        
        self.scene = GraphicsScene()
        self.view = GraphicsView()
        self.view.setScene(self.scene)
        self.graph_widget.addItem(self.view)
        
        self.graph = CustomGraphItem()
        self.scene.addItem(self.graph)
        
        # Add some sample data
        nodes_data = [
            (100, 100, 'Node A'),
            (200, 150, 'Node B'),
            (150, 250, 'Node C')
        ]
        connections_data = [
            ((100, 100), (200, 150), 'solid'),
            ((200, 150), (150, 250), 'dashed'),
            ((100, 100), (150, 250), 'dotted')
        ]
        
        self.graph.set_data(nodes_data, connections_data)
        
        # Enable mouse tracking
        self.graph.setFlag(self.graph.ItemIsMovable)
        self.graph.setFlag(self.graph.ItemIsSelectable)
        
        # Connect signals
        self.graph.scene().sigMouseMoved.connect(self.mouse_moved)
        
    def mouse_moved(self, pos):
        pass

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())