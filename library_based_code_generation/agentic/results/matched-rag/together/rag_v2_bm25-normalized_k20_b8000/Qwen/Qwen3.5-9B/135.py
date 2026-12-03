import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
import pyqtgraph as pg

def main():
    app = QApplication(sys.argv)
    
    # Create the main window
    win = pg.GraphicsLayoutWidget(title="Basic plotting examples")
    win.show()
    
    # Create a grid layout with 3 rows and 3 columns
    layout = win.nextRow()
    layout = pg.GraphicsLayout()
    layout.setSpacing(0)
    layout.setContentsMargins(0, 0, 0, 0)
    
    # Define plot items
    plots = []
    
    # 1. Basic array plotting
    p1 = pg.PlotWidget()
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    p1.plot(x, y)
    p1.setTitle("Basic Array Plot")
    layout.addLayout(p1, row=0, col=0)
    plots.append(p1)
    
    # 2. Multiple curves
    p2 = pg.PlotWidget()
    p2.plot(x, np.sin(x), pen='b')
    p2.plot(x, np.cos(x), pen='r')
    p2.plot(x, np.tan(x), pen='g')
    p2.setTitle("Multiple Curves")
    layout.addLayout(p2, row=0, col=1)
    plots.append(p2)
    
    # 3. Drawing with points
    p3 = pg.PlotWidget()
    p3.plot([1, 2, 3, 4, 5], [1, 4, 2, 3, 5], symbol='o', symbolSize=10, pen=None)
    p3.setTitle("Drawing with Points")
    layout.addLayout(p3, row=0, col=2)
    plots.append(p3)
    
    # 4. Parametric plot with grid enabled
    p4 = pg.PlotWidget()
    t = np.linspace(0, 4*np.pi, 100)
    p4.plot(t, np.sin(t), t, np.cos(t), pen='y')
    p4.enableAutoRange(x=True, y=True)
    p4.showGrid(x=True, y=True)
    p4.setTitle("Parametric Plot with Grid")
    layout.addLayout(p4, row=1, col=0)
    plots.append(p4)
    
    # 5. Scatter plot with axis labels and log scale
    p5 = pg.PlotWidget()
    x_scatter = np.random.random(50) * 10
    y_scatter = np.random.random(50) * 10
    p5.scatter(x_scatter, y_scatter, pen=None, symbol='o', symbolSize=5)
    p5.setLabel('left', 'Y Axis')
    p5.setLabel('bottom', 'X Axis')
    p5.setLogx(True)
    p5.setLogy(True)
    p5.setTitle("Scatter Plot with Log Scale")
    layout.addLayout(p5, row=1, col=1)
    plots.append(p5)
    
    # 6. Updating plot (will be updated by timer)
    p6 = pg.PlotWidget()
    p6.setTitle("Updating Plot")
    layout.addLayout(p6, row=1, col=2)
    plots.append(p6)
    
    # 7. Filled plot with axis disabled
    p7 = pg.PlotWidget()
    x_fill = np.linspace(0, 10, 100)
    y_fill = np.sin(x_fill)
    p7.fill(x_fill, y_fill, alpha=0.5)
    p7.showAxis('left', False)
    p7.showAxis('bottom', False)
    p7.setTitle("Filled Plot (No Axes)")
    layout.addLayout(p7, row=2, col=0)
    plots.append(p7)
    
    # 8. Region selection
    p8 = pg.PlotWidget()
    x_region = np.linspace(0, 10, 100)
    y_region = np.cos(x_region)
    p8.plot(x_region, y_region)
    roi = pg.ROI([0, 0], [10, 10], movable=True, addHandle=True, invertHandle=True)
    p8.addItem(roi)
    p8.enableAutoRange(x=True, y=True)
    p8.setTitle("Region Selection")
    layout.addLayout(p8, row=2, col=1)
    plots.append(p8)
    
    # 9. Zoom on selected region
    p9 = pg.PlotWidget()
    x_zoom = np.linspace(0, 10, 100)
    y_zoom = np.sin(x_zoom)
    p9.plot(x_zoom, y_zoom)
    roi_zoom = pg.ROI([0, 0], [10, 10], movable=True, addHandle=True, invertHandle=True)
    p9.addItem(roi_zoom)
    p9.enableAutoRange(x=True, y=True)
    p9.setTitle("Zoom on Selected Region")
    layout.addLayout(p9, row=2, col=2)
    plots.append(p9)
    
    # Create a timer to update the 6th plot
    timer = pg.QtCore.QTimer()
    timer.timeout.connect(lambda: update_plot(p6))
    timer.start(100)  # Update every 100ms
    
    sys.exit(app.exec_())

def update_plot(plot_widget):
    """Function to update the plot with new data"""
    x = np.linspace(0, 10, 100)
    y = np.sin(x + np.random.random())
    plot_widget.clear()
    plot_widget.plot(x, y, pen='r')
    plot_widget.setTitle("Updating Plot (Live)")

if __name__ == '__main__':
    main()