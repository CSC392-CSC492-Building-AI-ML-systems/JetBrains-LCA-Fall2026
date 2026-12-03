import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
from pyqtgraph import ScatterPlot, PlotWidget, PlotWindow, GLScatterPlotItem

def main():
    # Create the main application window
    app = QtWidgets.QApplication(sys.argv)
    win = PlotWindow()
    win.setWindowTitle("PyQtGraph Scatter Plot Demo")
    
    # Create a multi-plot widget
    mw = pg.MultiPlotWidget(rows=2, cols=2)
    win.addLayout(mw)
    
    # Generate random data
    np.random.seed(42)
    n_points = 1000
    x = np.random.random(n_points) * 10
    y = np.random.random(n_points) * 10
    
    # Plot 1: Identical and transform-invariant (Standard Scatter)
    p1 = PlotWidget()
    mw.addPlot(row=0, col=0, item=p1)
    sp1 = ScatterPlot(x=x, y=y, pen='g', brush='g', size=5)
    p1.addItem(sp1)
    p1.setLabel("Identical & Transform-Invariant")
    
    # Plot 2: Not identical but transform-invariant (Variable Size)
    p2 = PlotWidget()
    mw.addPlot(row=0, col=1, item=p2)
    sizes = np.random.random(n_points) * 10 + 5
    sp2 = ScatterPlot(x=x, y=y, pen='b', brush='b', size=sizes)
    p2.addItem(sp2)
    p2.setLabel("Variable Size (Transform-Invariant)")
    
    # Plot 3: Not identical and not transform-invariant (Variable Shape/Brush)
    p3 = PlotWidget()
    mw.addPlot(row=1, col=0, item=p3)
    # Using different brush colors and sizes to simulate non-identical, non-transform-invariant
    sp3 = ScatterPlot(x=x, y=y, pen='r', brush=pg.mkBrush('r'), size=10)
    # Manually update brush for each point to make them distinct
    for i in range(len(x)):
        sp3.setBrush(i, pg.mkBrush(f'#{np.random.randint(0, 0xFFFFFF):06x}'))
        sp3.setSize(i, np.random.randint(5, 20))
    p3.addItem(sp3)
    p3.setLabel("Distinct Shapes/Colors")
    
    # Plot 4: Performance test (Large dataset)
    p4 = PlotWidget()
    mw.addPlot(row=1, col=1, item=p4)
    large_n = 50000
    x_large = np.random.random(large_n) * 10
    y_large = np.random.random(large_n) * 10
    sp4 = ScatterPlot(x=x_large, y=y_large, pen='k', brush='k', size=3)
    p4.addItem(sp4)
    p4.setLabel("Performance Test (50k points)")
    
    # Enable click detection for all plots
    for i in range(4):
        mw.item(i).enableAutoRange(x=True, y=True)
        # Connect click signal to highlight
        def make_handler(plot_item, index):
            def handler(event):
                if event.button() == 1:
                    # Get clicked data
                    data = plot_item.getData()
                    # Simple distance check to find closest point
                    dists = np.sqrt((data['x'] - event.pos().x())**2 + (data['y'] - event.pos().y())**2)
                    closest_idx = np.argmin(dists)
                    # Highlight the point
                    plot_item.setBrush(closest_idx, pg.mkBrush('yellow'))
                    plot_item.setPen(closest_idx, pg.mkPen('yellow'))
            return handler
        
        # Note: The above handler logic is simplified. 
        # PyQtGraph ScatterPlot has built-in click handling via plotClicked if configured,
        # but for custom highlighting logic as requested:
        plot_item = mw.item(i)
        plot_item.sigClicked.connect(lambda e, idx=i: highlight_point(plot_item, e, idx))
        
    def highlight_point(plot_item, event, idx):
        if event.button() == 1:
            data = plot_item.getData()
            dists = np.sqrt((data['x'] - event.pos().x())**2 + (data['y'] - event.pos().y())**2)
            closest_idx = np.argmin(dists)
            plot_item.setBrush(closest_idx, pg.mkBrush('yellow'))
            plot_item.setPen(closest_idx, pg.mkPen('yellow'))

    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()