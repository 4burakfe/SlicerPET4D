"""
Progress window of a registration with the iterative engine (sitkreg.register(onIteration=...)): an overall bar over
all levels of the run (rigid, affine, B-spline, each with its resolution levels), a bar of the iterations of the
current level, the details one per line (so the window does not grow with long texts), and the metric of the current
level drawn live (as SPM draws its registration). Other engines (BRAINSFit) only give step texts: the overall bar then
follows the steps.

    window = RegistrationProgress("Normalization")
    try:
        logic.register(fixed, moving, settings, progress=window.progress, onIteration=window.update)
    finally:
        window.close()
"""

import time

import qt

PLOT_WIDTH = 460
PLOT_HEIGHT = 180
REDRAW_SECONDS = 0.15       # the plot is drawn again at most this often
EVENTS_SECONDS = 0.05       # Qt events processed at most this often (Cancel, repaint)


def _duration(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def planText(plan):
    """One line per stage of a run's plan: 'Rigid: 8, 4, 2, 1 mm'; B-spline levels with their grid: '8 (grid 40)'."""
    lines, current, sizes = [], None, []
    for entry in plan:
        if entry["stage"] != current:
            if current is not None:
                lines.append(f"{current}: {', '.join(sizes)} mm")
            current, sizes = entry["stage"], []
        grid = entry.get("gridMm")
        sizes.append(f"{entry['levelMm']:g}" + (f" (grid {grid:g})" if grid else ""))
    if current is not None:
        lines.append(f"{current}: {', '.join(sizes)} mm")
    return "\n".join(lines)


class RegistrationProgress:
    """A modal progress window; wasCanceled turns True when Cancel (or the window's close button) is pressed."""

    def __init__(self, title="Registration", parent=None):
        if parent is None:
            try:
                import slicer
                parent = slicer.util.mainWindow()
            except Exception:
                parent = None
        self.wasCanceled = False
        self._plan = None
        self._index = None
        self._history = {}          # iteration -> metric of the current level
        self._info = None
        self._lastDraw = 0.0
        self._lastEvents = 0.0

        self.dialog = qt.QDialog(parent)
        self.dialog.setWindowTitle(title)
        self.dialog.setWindowModality(qt.Qt.ApplicationModal)
        self.dialog.setMinimumWidth(PLOT_WIDTH + 40)
        layout = qt.QVBoxLayout(self.dialog)

        self.statusLabel = qt.QLabel("Starting...")
        self.statusLabel.setWordWrap(True)
        font = self.statusLabel.font
        font.setBold(True)
        self.statusLabel.setFont(font)
        layout.addWidget(self.statusLabel)

        self.planLabel = qt.QLabel("")
        self.planLabel.setWordWrap(True)
        self.planLabel.visible = False
        layout.addWidget(self.planLabel)

        self.overallBar = qt.QProgressBar()
        self.overallBar.setRange(0, 1000)
        self.overallBar.setValue(0)
        self.overallBar.setFormat("Overall: %p%")
        layout.addWidget(self.overallBar)

        self.detailLabel = qt.QLabel("")
        self.detailLabel.setWordWrap(True)
        layout.addWidget(self.detailLabel)

        self.iterationBar = qt.QProgressBar()
        self.iterationBar.setRange(0, 1)
        self.iterationBar.setValue(0)
        self.iterationBar.setFormat("Iteration")
        self.iterationBar.visible = False
        layout.addWidget(self.iterationBar)

        self.plotLabel = qt.QLabel()
        self.plotLabel.setFixedSize(PLOT_WIDTH, PLOT_HEIGHT)
        self.plotLabel.visible = False
        layout.addWidget(self.plotLabel)

        buttons = qt.QHBoxLayout()
        buttons.addStretch(1)
        self.cancelButton = qt.QPushButton("Cancel")
        self.cancelButton.connect("clicked()", self._cancel)
        buttons.addWidget(self.cancelButton)
        layout.addLayout(buttons)
        self.dialog.connect("rejected()", self._cancel)
        self.dialog.show()
        self._events(force=True)

    # -- callbacks -----------------------------------------------------------------------------------------------
    def progress(self, index, total, text):
        """DynamicPETRegistrationLogic.register's progress(index, total, text): the text as the status; the overall
        bar follows the steps until the engine reports its levels. Returns False to stop."""
        self.setStatus(text)
        if self._plan is None and total:
            self.overallBar.setValue(int(1000 * min(1.0, float(index) / float(total))))
            self.overallBar.setFormat(f"Overall: step {min(int(index) + 1, int(total))} of {int(total)}")
        self._events()
        return not self.wasCanceled

    def setStatus(self, text):
        self.statusLabel.setText(str(text))

    def update(self, info):
        """sitkreg.register's onIteration(info)."""
        plan = info.get("plan") or []
        if plan is not self._plan:
            self._plan = plan
            self.planLabel.setText("Levels of the run:\n" + planText(plan))
            self.planLabel.visible = True
            self.iterationBar.visible = True
            self.plotLabel.visible = True
        index = int(info.get("index", 0))
        if index != self._index:
            self._index = index
            self._history = {}
            self._lastDraw = 0.0
        iteration = int(info.get("iteration", 0))
        maximum = max(1, int(info.get("maxIterations", 1)))
        metric = float(info.get("metric", 0.0))
        if metric == metric:                       # not NaN
            self._history[iteration] = metric
        self._info = info
        total = max(1, len(plan))
        fraction = (index + min(1.0, (iteration + 1) / float(maximum))) / total
        self.overallBar.setValue(int(1000 * min(1.0, fraction)))
        self.overallBar.setFormat(f"Overall: level {index + 1} of {total} (%p%)")
        self.iterationBar.setRange(0, maximum)
        self.iterationBar.setValue(min(iteration + 1, maximum))
        self.iterationBar.setFormat(f"Iteration {min(iteration + 1, maximum)} of at most {maximum}")
        self.detailLabel.setText(
            f"Stage: {info.get('stage', '')}\n"
            f"Level: {int(info.get('level', 0)) + 1} of {int(info.get('levels', 1))} "
            f"(images {float(info.get('levelMm', 0.0)):g} mm"
            + (f", control points {float(info['gridMm']):g} mm apart" if info.get("gridMm") else "") + ")\n"
            f"Metric: {metric:.5f} (mutual information, lower is better)\n"
            f"Elapsed: {_duration(info.get('seconds', 0.0))}")
        now = time.time()
        if now - self._lastDraw >= REDRAW_SECONDS:
            self._lastDraw = now
            self._drawPlot()
        self._events()

    def close(self):
        try:
            self.dialog.disconnect("rejected()", self._cancel)
        except Exception:
            pass
        self.dialog.close()
        self.dialog.deleteLater()

    # -- internals -----------------------------------------------------------------------------------------------
    def _cancel(self):
        self.wasCanceled = True
        self.setStatus("Cancelling at the next iteration...")

    def _events(self, force=False):
        now = time.time()
        if force or now - self._lastEvents >= EVENTS_SECONDS:
            self._lastEvents = now
            qt.QApplication.processEvents()

    def _colors(self):
        try:
            palette = self.plotLabel.palette
            return palette.color(qt.QPalette.Base), palette.color(qt.QPalette.Text)
        except Exception:
            return qt.QColor("white"), qt.QColor("black")

    def _drawPlot(self):
        """Metric against iteration for the current level (each level has its own images, so its own scale)."""
        background, foreground = self._colors()
        pixmap = qt.QPixmap(PLOT_WIDTH, PLOT_HEIGHT)
        pixmap.fill(background)
        painter = qt.QPainter(pixmap)
        try:
            painter.setRenderHint(qt.QPainter.Antialiasing)
            left, right, top, bottom = 64, 12, 22, 26
            width, height = PLOT_WIDTH - left - right, PLOT_HEIGHT - top - bottom
            painter.setPen(qt.QPen(foreground))
            info = self._info or {}
            painter.drawText(left, 15, f"{info.get('stage', '')}, images {float(info.get('levelMm', 0.0)):g} mm")
            painter.drawRect(left, top, width, height)
            points = sorted(self._history.items())
            if not points:
                return
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            xMax = max(10, max(xs))
            yLow, yHigh = min(ys), max(ys)
            if yHigh - yLow < 1e-6:
                yLow, yHigh = yLow - 5e-4, yHigh + 5e-4
            pad = 0.05 * (yHigh - yLow)
            yLow, yHigh = yLow - pad, yHigh + pad

            def at(x, y):
                return (int(round(left + width * x / float(xMax))),
                        int(round(top + height * (yHigh - y) / (yHigh - yLow))))

            painter.drawText(4, top + 10, f"{yHigh:.4f}")
            painter.drawText(4, top + height, f"{yLow:.4f}")
            painter.drawText(left, PLOT_HEIGHT - 8, "0")
            painter.drawText(left + width - 30, PLOT_HEIGHT - 8, f"{xMax}")
            painter.drawText(left + width // 2 - 25, PLOT_HEIGHT - 8, "iteration")
            pen = qt.QPen(qt.QColor(42, 130, 218))
            pen.setWidth(2)
            painter.setPen(pen)
            previous = at(xs[0], ys[0])
            for x, y in zip(xs[1:], ys[1:]):
                point = at(x, y)
                painter.drawLine(previous[0], previous[1], point[0], point[1])
                previous = point
            painter.drawEllipse(previous[0] - 2, previous[1] - 2, 4, 4)
        finally:
            painter.end()
            self.plotLabel.setPixmap(pixmap)
