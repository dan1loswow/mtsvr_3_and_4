
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from OpenGL.GL import glGetString, GL_VERSION, GL_RENDERER


class OpenGLTestWidget(QOpenGLWidget):
    def initializeGL(self):
        version = glGetString(GL_VERSION)
        renderer = glGetString(GL_RENDERER)

        print("OpenGL успешно инициализирован!")
        print("Версия:", version.decode() if version else "Не определена")
        print("Видеоустройство:", renderer.decode() if renderer else "Не определено")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Проверка OpenGL")
        self.resize(800, 600)

        self.viewer = OpenGLTestWidget()
        self.setCentralWidget(self.viewer)


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
