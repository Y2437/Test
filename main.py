from PyQt6.QtCore import QTimer
from imageprocessing import *
from handwriting import *
from model import *
if __name__ == '__main__':
    app = QApplication(sys.argv)
    font = app.font()
    font.setFamily("SimHei")
    app.setFont(font)
    window = HandwritingApp()
    window.show()
    MODEL=Model(init_from_pre=True)
    def check_analysis():
        if window.in_analysis:
            try:
                window.in_analysis = False
                img=process_with_pillow(window.drawing_board.get_image())
                ans=MODEL.get_output(img)
                print(ans)
                window.set_text(ans.argmax())
            except Exception as e:
                print(e)
    timer = QTimer()
    timer.timeout.connect(check_analysis)
    timer.start(10)
    try:
        sys.exit(app.exec())
    except KeyboardInterrupt:
        print("程序被强制退出")
        sys.exit(0)