"""The PET4D banner (Qt): Resources/Images/banner.jpg, shown at the top of the module panels and scaled to the panel's
width with its aspect ratio kept. Hidden when the picture is missing; extensions that embed these panels in their own
workflow (Mergen) hide it there."""

import os

import qt

BANNER_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Resources", "Images",
                           "banner.jpg")


class PET4DBanner(qt.QLabel):
    """A label that shows the banner picture at the panel's width (aspect kept, sharp on scaled displays)."""

    def __init__(self, parent=None):
        if parent is None:
            qt.QLabel.__init__(self)
        else:
            qt.QLabel.__init__(self, parent)
        self._pixmap = None
        self._shownWidth = -1
        self.setAlignment(qt.Qt.AlignCenter)
        self.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.setMinimumWidth(1)
        self.setFixedHeight(120)
        self.toolTip = "PET4D: DICOM Gated / Dynamic PET"
        if os.path.exists(BANNER_PATH):
            pixmap = qt.QPixmap(BANNER_PATH)
            self._pixmap = None if pixmap.isNull() else pixmap
        if self._pixmap is None:
            self.hide()

    def hasPicture(self):
        return self._pixmap is not None

    def _fit(self):
        if self._pixmap is None:
            return
        width = self.contentsRect().width()
        if width < 20 or width == self._shownWidth:
            return
        self._shownWidth = width
        try:
            ratio = float(self.devicePixelRatioF())
        except Exception:       # noqa: BLE001 - older Qt
            ratio = 1.0
        scaled = self._pixmap.scaledToWidth(int(round(width * ratio)), qt.Qt.SmoothTransformation)
        try:
            scaled.setDevicePixelRatio(ratio)
        except Exception:       # noqa: BLE001 - older Qt
            pass
        self.setFixedHeight(int(round(scaled.height() / ratio)))
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        qt.QLabel.resizeEvent(self, event)
        self._fit()


def addBanner(widget):
    """Put the banner at the top of a module panel (right under Slicer's Reload & Test section) and keep it as
    widget.banner."""
    widget.banner = PET4DBanner()
    widget.layout.addWidget(widget.banner)
    return widget.banner
