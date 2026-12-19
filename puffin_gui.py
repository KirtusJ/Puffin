"""Start Puffin's local desktop application."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "torch-cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        import tkinter as tk
    except ImportError:
        parser.error("This window needs Python with Tk support. You can also use puffin.py.")
    from gui.desktop import PuffinWindow

    try:
        root = tk.Tk()
    except tk.TclError as error:
        parser.error(f"Can't open a desktop window ({error}). You can also use puffin.py.")
    PuffinWindow(root, args.device)
    root.mainloop()


if __name__ == "__main__":
    main()
