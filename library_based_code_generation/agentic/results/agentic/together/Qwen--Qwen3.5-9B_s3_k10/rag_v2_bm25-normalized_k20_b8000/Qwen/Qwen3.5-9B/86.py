import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
from pyqtgraph.graphicsItems.ScatterPlotItem import ScatterPlotItem
from pyqtgraph import PlotWidget

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = pg.GraphicsLayoutWidget()
    win.setWindowTitle("PyQtGraph Scatter Plot Demo")
    
    # Generate random data
    np.random.seed(42)
    n_points = 500
    x = np.random.random(n_points) * 10
    y = np.random.random(n_points) * 10
    
    # Plot 1: Identical and transform-invariant (default scatter)
    p1 = win.addPlot(title="1. Identical & Transform-Invariant")
    s1 = p1.scatter(x, y, pen=None, brush=(255, 0, 0, 100), size=10, symbol='o')
    s1.setClickable(True)
    
    # Plot 2: Not identical but transform-invariant (different sizes)
    p2 = win.addPlot(title="2. Not Identical but Transform-Invariant")
    sizes = np.random.randint(5, 20, n_points)
    s2 = p2.scatter(x, y, pen=None, brush=(0, 255, 0, 100), size=sizes, symbol='o')
    s2.setClickable(True)
    
    # Plot 3: Not transform-invariant and not identical (different symbols and sizes)
    p3 = win.addPlot(title="3. Not Transform-Invariant & Not Identical")
    symbols = np.random.choice(['o', 's', '^', 'd', 'p'], n_points)
    sizes3 = np.random.randint(5, 25, n_points)
    s3 = p3.scatter(x, y, pen=None, brush=(0, 0, 255, 100), size=sizes3, symbol=symbols)
    s3.setClickable(True)
    
    # Plot 4: Performance test (large dataset)
    p4 = win.addPlot(title="4. Performance Test (Large Dataset)")
    n_large = 50000
    x_large = np.random.random(n_large) * 10
    y_large = np.random.random(n_large) * 10
    s4 = p4.scatter(x_large, y_large, pen=None, brush=(255, 255, 0, 50), size=5, symbol='o')
    s4.setClickable(True)
    
    # Add click handling for all plots
    def handle_click(event):
        item = event.item()
        if isinstance(item, ScatterPlotItem):
            for point in item.points():
                item.highlightPoint(point)
    
    s1.sigClicked.connect(handle_click)
    s2.sigClicked.connect(handle_click)
    s3.sigClicked.connect(handle_click)
    s4.sigClicked.connect(handle_click)
    
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()