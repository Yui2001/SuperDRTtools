"""Application identity shared by source, installed and frozen builds."""

from pathlib import Path
import sys

from PyQt5 import QtCore, QtGui


def application_icon():
    assets = Path(__file__).resolve().parent.parent / 'assets'
    # Eager pixmaps avoid depending on a lazy ICO plugin when a native HWND is
    # created later by Qt (especially in a one-file frozen application).
    pixmap = QtGui.QPixmap(str(assets / 'superdrttools.png'))
    icon = QtGui.QIcon()
    if not pixmap.isNull():
        for size in (16, 24, 32, 48, 64, 128, 256):
            icon.addPixmap(pixmap.scaled(size, size, QtCore.Qt.KeepAspectRatio,
                                        QtCore.Qt.SmoothTransformation))
    else:
        icon = QtGui.QIcon(str(assets / 'superdrttools.ico'))
    return icon


def configure_process_identity():
    """Set the taskbar identity before QApplication creates native windows."""
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('SuperDRTtools.Desktop')


def configure_application_identity(app):
    app.setApplicationName('SuperDRTtools')
    app.setWindowIcon(application_icon())


def apply_native_window_icon(window):
    """Supply Windows with explicit large/small HICONs after HWND creation."""
    if sys.platform != 'win32':
        return
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR,
                                 wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                    ctypes.c_size_t, ctypes.c_ssize_t]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    user32.DestroyIcon.argtypes = [wintypes.HICON]
    user32.DestroyIcon.restype = wintypes.BOOL
    path = Path(__file__).resolve().parent.parent / 'assets' / 'superdrttools.ico'
    handles = []
    for kind, size in ((0, 16), (1, 32)):
        size = round(size * window.devicePixelRatioF())
        handle = user32.LoadImageW(None, str(path), 1, size, size, 0x10)
        if handle:
            user32.SendMessageW(int(window.winId()), 0x80, kind, handle)  # WM_SETICON
            handles.append(handle)
    # Windows borrows these handles; retain them for the lifetime of the window.
    if handles:
        window.destroyed.connect(lambda *_: [user32.DestroyIcon(handle) for handle in handles])
