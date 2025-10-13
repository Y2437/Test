import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                            QHBoxLayout, QPushButton, QLineEdit)
from PyQt6.QtGui import QPainter, QPen, QImage, QFont
from PyQt6.QtCore import Qt
import imageprocessing
import numpy as np
class DrawingBoard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bg_color = Qt.GlobalColor.white
        self.paths = []
        self.current_path = []
        self.pen_color = Qt.GlobalColor.black
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(self.bg_color)

    def set_pen_color(self, color):
        self.pen_color = color

    def clear_board(self):
        self.paths = []
        self.current_path = []
        self.image.fill(self.bg_color)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.current_path = [(event.pos(), self.pen_color)]
            self.update()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.current_path:
            self.current_path.append((event.pos(), self.pen_color))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.current_path:
            self.paths.append(self.current_path)
            self.current_path = []
            self._draw_to_image()

    def _draw_to_image(self):
        painter = QPainter(self.image)
        painter.fillRect(self.image.rect(), self.bg_color)
        self._draw_all_paths(painter)
        painter.end()

    def _draw_all_paths(self, painter):
        for path in self.paths:
            self._draw_path(painter, path)
        if self.current_path:
            self._draw_path(painter, self.current_path)

    def get_image(self):
        return self.image.copy()

    @staticmethod
    def _draw_path(painter, path):
        if len(path) < 2:
            return
        first_point, color = path[0]
        pen = QPen(color, 25, Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        for i in range(1, len(path)):
            prev_point = path[i - 1][0]
            curr_point = path[i][0]
            painter.drawLine(prev_point, curr_point)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)
        if self.current_path:
            self._draw_path(painter, self.current_path)

    def resizeEvent(self, event):
        if self.width() > self.image.width() or self.height() > self.image.height():
            new_image = QImage(max(self.width(), self.image.width()),
                               max(self.height(), self.image.height()),
                               QImage.Format.Format_RGB32)
            new_image.fill(self.bg_color)
            painter = QPainter(new_image)
            painter.drawImage(0, 0, self.image)
            self.image = new_image
        super().resizeEvent(event)


class HandwritingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.drawing_board = DrawingBoard(self)
        self.in_analysis =False
        self.recognize_btn = QPushButton("识别")
        self.clear_btn = QPushButton("清除")
        self.img_array =np.array(None,dtype=float)
        self.text_box = QLineEdit()
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Hand Writing Num Analysis")
        self.setGeometry(100, 100, 800, 400)
        self.text_box.setReadOnly(True)
        self.text_box.setFont(QFont('SimHei',250))
        self.text_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recognize_btn.clicked.connect(self.on_recognize_click)
        self.clear_btn.clicked.connect(self.drawing_board.clear_board)

        top_layout = QHBoxLayout()
        top_layout.addWidget(self.drawing_board, 1)
        top_layout.addWidget(self.text_box, 1)
        top_layout.setSpacing(10)

        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch(1)
        bottom_layout.addWidget(self.recognize_btn)
        bottom_layout.addWidget(self.clear_btn)
        bottom_layout.addStretch(1)
        bottom_layout.setSpacing(20)

        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.addLayout(top_layout, 8)
        main_layout.addLayout(bottom_layout, 1)
        main_layout.setSpacing(10)
        self.setCentralWidget(main_widget)

    def on_recognize_click(self):
        self.img_array = imageprocessing.process_with_pillow(self.drawing_board.get_image())
        self.in_analysis = True
    def set_text(self,a):
        self.text_box.setText(str(a)+"")


def init_app():
    app = QApplication(sys.argv)
    font = app.font()
    font.setFamily("SimHei")
    app.setFont(font)
    window = HandwritingApp()
    window.show()
    sys.exit(app.exec())
if __name__ == '__main__':
    init_app()